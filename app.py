from __future__ import annotations

import json
from pathlib import Path
import sklearn
from flask import Flask, Response, jsonify, redirect, render_template, request, url_for

from config import Config
from backend.analytics import (
    filter_restaurants,
    get_cuisine_analysis,
    get_explorer_filter_options,
    get_geographic_analysis,
    get_overview_charts,
    get_overview_kpis,
    get_price_analysis,
    get_rating_analysis,
)
from backend.data_loader import get_dataset
from backend.database import get_prediction_by_id, get_recent_predictions, init_db, save_prediction
from backend.explainability import explain_single_prediction
from backend.exports import dataframe_to_csv_bytes, dataframe_to_excel_bytes
from backend.ml_pipeline import MODEL_NAMES, SCENARIO_FEATURES, load_metadata, predict_rating, train_and_save_all


def _parse_explorer_params(args) -> dict:
    def _opt_float(val: str | None) -> float | None:
        if val is None or val.strip() == "":
            return None
        try:
            return float(val)
        except ValueError:
            return None

    def _opt_int(val: str | None) -> int | None:
        if val is None or val.strip() == "":
            return None
        try:
            return int(val)
        except ValueError:
            return None

    page = _opt_int(args.get("page")) or 1
    return {
        "search": args.get("search", "").strip(),
        "city": args.get("city", "").strip(),
        "cuisine": args.get("cuisine", "").strip(),
        "min_rating": _opt_float(args.get("min_rating")),
        "max_rating": _opt_float(args.get("max_rating")),
        "price_range": _opt_int(args.get("price_range")),
        "online_delivery": args.get("online_delivery", "").strip(),
        "table_booking": args.get("table_booking", "").strip(),
        "sort_by": args.get("sort_by", "rating_desc").strip(),
        "page": max(1, page),
    }


def create_app(test_config: dict | None = None) -> Flask:
    """Flask application factory for Restaurant Data Analysis & Rating Prediction."""
    app = Flask(
        __name__,
        template_folder="frontend/templates",
        static_folder="frontend/static",
    )
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    data_path = str(app.config["DATA_PATH"])
    models_dir = str(app.config["MODELS_DIR"])
    db_path = app.config["DB_PATH"]

    init_db(db_path)

    # Ensure saved .joblib tree models match the runtime scikit-learn version
    try:
        meta = load_metadata(models_dir)
        if meta.get("sklearn_version") != sklearn.__version__:
            train_and_save_all(data_path=data_path, models_dir=models_dir)
    except Exception:
        if Path(data_path).exists():
            train_and_save_all(data_path=data_path, models_dir=models_dir)

    @app.context_processor
    def inject_globals():
        return {
            "project_title": "Restaurant Data Analysis & Rating Prediction",
            "active_endpoint": request.endpoint or "overview",
        }

    @app.route("/")
    def overview():
        df = get_dataset(data_path)
        kpis = get_overview_kpis(df)
        charts = get_overview_charts(df)
        return render_template("overview.html", kpis=kpis, charts_json=json.dumps(charts))

    @app.route("/explorer")
    def explorer():
        df = get_dataset(data_path)
        params = _parse_explorer_params(request.args)
        options = get_explorer_filter_options(df)

        filtered = filter_restaurants(
            df,
            search=params["search"],
            city=params["city"],
            cuisine=params["cuisine"],
            min_rating=params["min_rating"],
            max_rating=params["max_rating"],
            price_range=params["price_range"],
            online_delivery=params["online_delivery"],
            table_booking=params["table_booking"],
            sort_by=params["sort_by"],
        )

        total_matches = len(filtered)
        page_size = app.config["PAGE_SIZE"]
        total_pages = max(1, (total_matches + page_size - 1) // page_size)
        page = min(params["page"], total_pages)
        start = (page - 1) * page_size
        end = start + page_size

        cols = [
            "Restaurant ID",
            "Restaurant Name",
            "City",
            "Locality",
            "Cuisines",
            "Aggregate rating",
            "Rating text",
            "Votes",
            "Price range",
            "Average Cost for two",
            "Currency",
            "Has Online delivery",
            "Has Table booking",
        ]
        records = filtered.iloc[start:end][cols].to_dict(orient="records")

        return render_template(
            "explorer.html",
            records=records,
            total_matches=total_matches,
            page=page,
            total_pages=total_pages,
            params=params,
            options=options,
        )

    @app.route("/geographic")
    def geographic():
        df = get_dataset(data_path)
        geo = get_geographic_analysis(df)
        return render_template("geographic.html", geo=geo, geo_json=json.dumps(geo))

    @app.route("/cuisines")
    def cuisines():
        df = get_dataset(data_path)
        data = get_cuisine_analysis(df)
        return render_template("cuisines.html", data=data, data_json=json.dumps(data))

    @app.route("/ratings")
    def ratings():
        df = get_dataset(data_path)
        data = get_rating_analysis(df)
        return render_template("ratings.html", data=data, data_json=json.dumps(data))

    @app.route("/pricing")
    def pricing():
        df = get_dataset(data_path)
        data = get_price_analysis(df)
        return render_template("pricing.html", data=data, data_json=json.dumps(data))

    @app.route("/performance")
    def performance():
        meta = load_metadata(models_dir)
        selected_scenario = request.args.get("scenario", "full_dataset_audit")
        if selected_scenario not in meta["scenarios"]:
            selected_scenario = "full_dataset_audit"
        scenario_data = meta["scenarios"][selected_scenario]
        return render_template(
            "performance.html",
            metadata=meta,
            selected_scenario=selected_scenario,
            scenario_data=scenario_data,
            scenario_json=json.dumps(scenario_data),
        )

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        df = get_dataset(data_path)
        options = get_explorer_filter_options(df)
        meta = load_metadata(models_dir)

        prediction_result = None
        explanation = []
        error_msg = None

        form_data = {
            "scenario": "rated_with_votes",
            "model_key": "random_forest",
            "city": "New Delhi",
            "primary_cuisine": "North Indian",
            "price_range": "2",
            "average_cost": "600",
            "votes": str(meta["defaults"]["median_votes"]),
            "has_table_booking": "0",
            "has_online_delivery": "1",
            "cuisine_count": "2",
        }

        if request.method == "POST":
            form_data.update({k: request.form.get(k, v).strip() for k, v in form_data.items()})
            try:
                scenario = form_data["scenario"]
                model_key = form_data["model_key"]
                if scenario not in ("rated_with_votes", "pre_launch"):
                    raise ValueError("Invalid prediction scenario selected.")
                if model_key not in MODEL_NAMES:
                    raise ValueError("Invalid model selected.")

                price_range = int(form_data["price_range"])
                if price_range not in (1, 2, 3, 4):
                    raise ValueError("Price range must be between 1 and 4.")

                average_cost = float(form_data["average_cost"])
                if average_cost < 0 or average_cost > 1000000:
                    raise ValueError("Average cost for two must be between 0 and 1,000,000.")

                votes = int(form_data["votes"]) if scenario == "rated_with_votes" else 0
                if votes < 0 or votes > 100000:
                    raise ValueError("Votes must be between 0 and 100,000.")

                booking = 1 if form_data["has_table_booking"] == "1" else 0
                delivery = 1 if form_data["has_online_delivery"] == "1" else 0
                cuisine_count = max(1, min(10, int(form_data["cuisine_count"])))

                if not form_data["city"] or not form_data["primary_cuisine"]:
                    raise ValueError("City and Primary Cuisine are required.")

                payload = {
                    "city": form_data["city"],
                    "primary_cuisine": form_data["primary_cuisine"],
                    "price_range": price_range,
                    "average_cost": average_cost,
                    "votes": votes,
                    "has_table_booking": booking,
                    "has_online_delivery": delivery,
                    "cuisine_count": cuisine_count,
                }

                prediction_result = predict_rating(
                    payload, scenario=scenario, model_key=model_key, models_dir=models_dir
                )
                explanation = explain_single_prediction(
                    prediction_result["row_df"],
                    scenario=scenario,
                    model_key=model_key,
                    base_prediction=prediction_result["predicted_rating"],
                    models_dir=models_dir,
                )

                pred_id = save_prediction(
                    scenario=scenario,
                    model_name=prediction_result["model_name"],
                    city=payload["city"],
                    primary_cuisine=payload["primary_cuisine"],
                    price_range=price_range,
                    average_cost=average_cost,
                    has_table_booking=booking,
                    has_online_delivery=delivery,
                    votes=votes if scenario == "rated_with_votes" else None,
                    predicted_rating=prediction_result["predicted_rating"],
                    top_factors=explanation,
                    db_path=db_path,
                )
                return redirect(url_for("predict", pred_id=pred_id))
            except ValueError as exc:
                error_msg = str(exc)

        pred_id_arg = request.args.get("pred_id", type=int)
        if pred_id_arg and not prediction_result:
            saved = get_prediction_by_id(pred_id_arg, db_path=db_path)
            if saved:
                prediction_result = {
                    "predicted_rating": saved["predicted_rating"],
                    "model_name": saved["model_name"],
                    "scenario_label": SCENARIO_FEATURES[saved["scenario"]]["label"]
                    if saved["scenario"] in SCENARIO_FEATURES
                    else saved["scenario"],
                }
                explanation = saved["top_factors"]
                form_data.update(
                    {
                        "scenario": saved["scenario"],
                        "city": saved["city"],
                        "primary_cuisine": saved["primary_cuisine"],
                        "price_range": str(saved["price_range"]),
                        "average_cost": str(int(saved["average_cost"])),
                        "votes": str(saved["votes"]) if saved["votes"] is not None else form_data["votes"],
                        "has_table_booking": str(saved["has_table_booking"]),
                        "has_online_delivery": str(saved["has_online_delivery"]),
                    }
                )

        recent = get_recent_predictions(limit=10, db_path=db_path)
        city_meta_df = (
            df.groupby("City")
            .agg(
                currency=("Currency", lambda s: s.mode().iloc[0] if len(s.mode()) else ""),
                median_cost=("Average Cost for two", "median"),
                count=("Restaurant ID", "count"),
            )
            .round(0)
        )
        city_meta = {
            city: {
                "currency": row["currency"],
                "median_cost": int(row["median_cost"]),
                "count": int(row["count"]),
            }
            for city, row in city_meta_df.iterrows()
        }
        return render_template(
            "predict.html",
            options=options,
            model_names=MODEL_NAMES,
            form_data=form_data,
            prediction_result=prediction_result,
            explanation=explanation,
            recent_predictions=recent,
            city_meta_json=json.dumps(city_meta),
            error_msg=error_msg,
        )

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        data = request.get_json(silent=True) or {}
        try:
            scenario = str(data.get("scenario", "rated_with_votes")).strip()
            model_key = str(data.get("model_key", "random_forest")).strip()
            if scenario not in ("rated_with_votes", "pre_launch"):
                raise ValueError("Invalid prediction scenario selected.")
            if model_key not in MODEL_NAMES:
                raise ValueError("Invalid model selected.")

            price_range = int(data.get("price_range", 2))
            if price_range not in (1, 2, 3, 4):
                raise ValueError("Price range must be between 1 and 4.")

            average_cost = float(data.get("average_cost", 400))
            if average_cost < 0 or average_cost > 1000000:
                raise ValueError("Average cost for two must be between 0 and 1,000,000.")

            votes = int(data.get("votes", 0)) if scenario == "rated_with_votes" else 0
            if votes < 0 or votes > 100000:
                raise ValueError("Votes must be between 0 and 100,000.")

            booking = 1 if str(data.get("has_table_booking", "0")) == "1" else 0
            delivery = 1 if str(data.get("has_online_delivery", "0")) == "1" else 0
            cuisine_count = max(1, min(10, int(data.get("cuisine_count", 1))))
            city = str(data.get("city", "")).strip()
            primary_cuisine = str(data.get("primary_cuisine", "")).strip()
            if not city or not primary_cuisine:
                raise ValueError("City and Primary Cuisine are required.")

            payload = {
                "city": city,
                "primary_cuisine": primary_cuisine,
                "price_range": price_range,
                "average_cost": average_cost,
                "votes": votes,
                "has_table_booking": booking,
                "has_online_delivery": delivery,
                "cuisine_count": cuisine_count,
            }
            result = predict_rating(payload, scenario=scenario, model_key=model_key, models_dir=models_dir)
            explanation = explain_single_prediction(
                result["row_df"],
                scenario=scenario,
                model_key=model_key,
                base_prediction=result["predicted_rating"],
                models_dir=models_dir,
            )
            save_prediction(
                scenario=scenario,
                model_name=result["model_name"],
                city=city,
                primary_cuisine=primary_cuisine,
                price_range=price_range,
                average_cost=average_cost,
                has_table_booking=booking,
                has_online_delivery=delivery,
                votes=votes if scenario == "rated_with_votes" else None,
                predicted_rating=result["predicted_rating"],
                top_factors=explanation,
                db_path=db_path,
            )
            recent = get_recent_predictions(limit=10, db_path=db_path)
            return jsonify(
                {
                    "predicted_rating": result["predicted_rating"],
                    "model_name": result["model_name"],
                    "scenario_label": result["scenario_label"],
                    "explanation": explanation,
                    "recent_predictions": recent,
                }
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            return jsonify({"error": "Prediction failed due to an unexpected server error."}), 500

    # --- Export Routes ---

    @app.route("/export/restaurants.<fmt>")
    def export_restaurants(fmt: str):
        if fmt not in ("csv", "xlsx"):
            return jsonify({"error": "Unsupported export format"}), 400
        df = get_dataset(data_path)
        params = _parse_explorer_params(request.args)
        filtered = filter_restaurants(
            df,
            search=params["search"],
            city=params["city"],
            cuisine=params["cuisine"],
            min_rating=params["min_rating"],
            max_rating=params["max_rating"],
            price_range=params["price_range"],
            online_delivery=params["online_delivery"],
            table_booking=params["table_booking"],
            sort_by=params["sort_by"],
        ).head(app.config["MAX_EXPORT_ROWS"])

        export_cols = [
            "Restaurant ID",
            "Restaurant Name",
            "Country",
            "City",
            "Locality",
            "Cuisines",
            "Aggregate rating",
            "Rating text",
            "Votes",
            "Price range",
            "Average Cost for two",
            "Currency",
            "Has Online delivery",
            "Has Table booking",
        ]
        out_df = filtered[export_cols]
        if fmt == "csv":
            return Response(
                dataframe_to_csv_bytes(out_df),
                mimetype="text/csv",
                headers={"Content-Disposition": "attachment; filename=restaurants_filtered.csv"},
            )
        return Response(
            dataframe_to_excel_bytes(out_df, sheet_name="Restaurants"),
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": "attachment; filename=restaurants_filtered.xlsx"},
        )

    @app.route("/healthz")
    def health_check():
        return jsonify({"status": "healthy"}), 200

    @app.route("/about")
    def about():
        return render_template("about.html")

    @app.route("/privacy")
    def privacy():
        return render_template("privacy.html")

    @app.route("/cookies")
    def cookies():
        return render_template("cookies.html")

    @app.route("/terms")
    def terms():
        return render_template("terms.html")

    @app.after_request
    def apply_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' https://cdn.plot.ly; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; "
            "img-src 'self' data: blob:; "
            "connect-src 'self' https://cdn.plot.ly;"
        )
        return response

    @app.errorhandler(404)
    def page_not_found(_):
        return render_template("error.html", code=404, message="The requested page was not found."), 404

    @app.errorhandler(500)
    def internal_error(_):
        if request.path.startswith("/api/"):
            return jsonify({"error": "An unexpected server error occurred."}), 500
        return render_template("error.html", code=500, message="An unexpected internal error occurred."), 500

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
