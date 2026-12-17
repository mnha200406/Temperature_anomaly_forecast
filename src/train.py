from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from ridge_regression import RidgeRegression
# TODO (Thành viên 1 & 2): Import thuật toán của bạn tại đây
# from sklearn.linear_model import LinearRegression, Ridge
# from sklearn.pipeline import Pipeline
# from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# ==============================================================================
# 1. KHỐI HẠ TẦNG DÙNG CHUNG (KHÓA CHUẨN CHO CẢ NHÓM)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

clean_df = pd.read_csv(DATA_DIR / "global_annual_clean.csv")
feat_df = pd.read_csv(DATA_DIR / "global_features.csv")

FEATURE_COLS = [
    "year", "lag_1", "lag_2", "lag_3",
    "rolling_mean_5", "rolling_mean_10", "momentum_5y"
]
TARGET_COL = "temperature_anomaly"

all_years = clean_df["year"].tolist()
all_values = clean_df["temperature_anomaly"].tolist()


# ==============================================================================
# 2. HÀM LÕI DỰ BÁO ĐỆ QUY 2 BƯỚC & ĐÁNH GIÁ CUỐN CHIẾU (DÙNG CHUNG)
# ==============================================================================
def build_feature_row(target_year: int, history_values: list[float]) -> pd.DataFrame:
    """Tính lại đúng 7 đặc trưng cho năm target_year từ chuỗi nhiệt độ đến target_year - 1."""
    return pd.DataFrame([{
        "year": target_year,
        "lag_1": history_values[-1],
        "lag_2": history_values[-2],
        "lag_3": history_values[-3],
        "rolling_mean_5": float(np.mean(history_values[-5:])),
        "rolling_mean_10": float(np.mean(history_values[-10:])),
        "momentum_5y": (history_values[-1] - history_values[-5]) / 4.0,
    }])


def recursive_2step_predict(model, target_year_1: int, hist_until_t0: list[float]) -> tuple[float, float]:
    """Dự báo đệ quy 2 bước: từ t0 -> t0+1 (bước 1) -> t0+2 (bước 2)."""
    x_step1 = build_feature_row(target_year_1, hist_until_t0)
    pred_1 = float(model.predict(x_step1)[0])

    hist_step2 = hist_until_t0 + [pred_1]
    x_step2 = build_feature_row(target_year_1 + 1, hist_step2)
    pred_2 = float(model.predict(x_step2)[0])
    return pred_1, pred_2


def evaluate_rolling_origin(estimator, start_year: int, end_year: int) -> tuple[float, float]:
    """Đánh giá cuốn chiếu Rolling-Origin chân trời 2 bước trên đoạn [start_year, end_year]."""
    y_true, y_pred = [], []

    for eval_year in range(start_year, end_year + 1):
        cutoff_year = eval_year - 2
        train_sub = feat_df[feat_df["year"] <= cutoff_year]

        model_fold = clone(estimator)
        model_fold.fit(train_sub[FEATURE_COLS], train_sub[TARGET_COL])

        hist_cutoff = [v for y, v in zip(all_years, all_values) if y <= cutoff_year]
        _, pred_step2 = recursive_2step_predict(model_fold, cutoff_year + 1, hist_cutoff)

        actual_val = float(clean_df.loc[clean_df["year"] == eval_year, TARGET_COL].iloc[0])
        y_true.append(actual_val)
        y_pred.append(pred_step2)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    return mae, rmse


# ==============================================================================
# 3. PHẦN HOÀN THIỆN: MÔ HÌNH RANDOM FOREST
# ==============================================================================
def build_random_forest() -> RandomForestRegressor:
    """Tinh chỉnh max_depth & min_samples_leaf cho Random Forest trên tập Validation (2006–2015)."""
    print("[Random Forest] Đang tinh chỉnh siêu tham số trên tập Validation (2006–2015)...")
    best_params = {"max_depth": 5, "min_samples_leaf": 3}
    best_rmse = float("inf")

    for depth in [3, 5, 7, None]:
        for min_leaf in [2, 3, 5]:
            candidate = RandomForestRegressor(
                n_estimators=200,
                max_depth=depth,
                min_samples_leaf=min_leaf,
                random_state=42
            )
            val_mae, val_rmse = evaluate_rolling_origin(candidate, 2006, 2015)
            print(f"  -> depth={str(depth):<4} | min_leaf={min_leaf} | Val MAE={val_mae:.4f} | Val RMSE={val_rmse:.4f}")
            if val_rmse < best_rmse:
                best_rmse = val_rmse
                best_params = {"max_depth": depth, "min_samples_leaf": min_leaf}

    print(f"  => Chốt Random Forest: {best_params} (Val RMSE={best_rmse:.4f})\n")
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=best_params["max_depth"],
        min_samples_leaf=best_params["min_samples_leaf"],
        random_state=42
    )


# ==============================================================================
# 4. KHUNG SƠ BỘ CHO 2 THÀNH VIÊN CÒN LẠI (CHỈ CẦN ĐIỀN CODE VÀO ĐÂY)
# ==============================================================================
def build_linear_regression() -> Pipeline:
    """Khởi tạo và đánh giá Linear Regression (kèm StandardScaler) trên tập Validation (2006–2015)."""
    print("[Linear Regression] Đang đánh giá mô hình trên tập Validation (2006–2015)...")

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])
    val_mae, val_rmse = evaluate_rolling_origin(model, 2006, 2015)

    print(f"  -> scaler=StandardScaler | fit_intercept=True | Val MAE={val_mae:.4f} | Val RMSE={val_rmse:.4f}")
    print(f"  => Chốt Linear Regression (Val RMSE={val_rmse:.4f})\n")

    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])


def build_ridge_regression():
    """
    [DÀNH CHO THÀNH VIÊN PHỤ TRÁCH RIDGE REGRESSION]
    Hướng dẫn:
      1. Dùng hàm evaluate_rolling_origin(candidate, 2006, 2015) để thử các alpha = [0.01, 0.1, 1.0, 5.0, 10.0, 20.0].
      2. Chọn alpha có Val RMSE thấp nhất.
      3. Thay dòng `return None` bằng:
         return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=best_alpha))])
    """
    print("[Ridge Regression] Dang tinh chinh alpha tren Validation (2006-2015)...")

    # Cac gia tri alpha thu nghiem
    alphas = [0.01, 0.1, 1.0, 5.0, 10.0, 20.0]

    best_alpha = None
    best_rmse = float("inf")

    # Thu tung gia tri alpha
    for alpha in alphas:

        candidate = RidgeRegression(alpha=alpha)

        val_mae, val_rmse = evaluate_rolling_origin(
            candidate, 2006, 2015
        )

        print(
            f"  -> alpha={alpha:<5} | "
            f"Val MAE={val_mae:.4f} | "
            f"Val RMSE={val_rmse:.4f}"
        )

        # Chon alpha co RMSE nho nhat
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_alpha = alpha

    print(
        f"  => Chot Ridge Regression: "
        f"alpha={best_alpha} (Val RMSE={best_rmse:.4f})\n"
    )

    return RidgeRegression(alpha=best_alpha)


# ==============================================================================
# 5. CHẠY ĐÁNH GIÁ TEST (2016–2025), LƯU MÔ HÌNH & XUẤT JSON CHO WEB
# ==============================================================================
def main():
    models_registry = [
        {
            "key": "random_forest",
            "name": "Random Forest",
            "color": "#e11d48",
            "estimator": build_random_forest(),
        },
        {
            "key": "linear_regression",
            "name": "Linear Regression",
            "color": "#2563eb",
            "estimator": build_linear_regression(),
        },
        {
            "key": "ridge_regression",
            "name": "Ridge Regression",
            "color": "#0d9488",
            "estimator": build_ridge_regression(),
        },
    ]

    print("=== KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST (2016–2025) & DỰ BÁO 2027 ===")
    results_list = []

    for cfg in models_registry:
        # Bỏ qua các mô hình chưa được thành viên lắp vào khung (estimator is None)
        if cfg["estimator"] is None:
            print(f"- {cfg['name']:<18} | [Chưa triển khai - Đang chờ thành viên cập nhật]")
            continue

        # 1. Đánh giá Rolling-Origin 2 bước trên tập Test (2016–2025)
        test_mae, test_rmse = evaluate_rolling_origin(cfg["estimator"], 2016, 2025)

        # 2. Huấn luyện trên toàn bộ chuỗi 1890–2025 & lưu trọng số (.joblib)
        final_model = clone(cfg["estimator"])
        final_model.fit(feat_df[FEATURE_COLS], feat_df[TARGET_COL])
        joblib.dump(final_model, MODELS_DIR / f"{cfg['key']}.joblib")

        # 3. Dự báo đệ quy 2026 -> 2027
        pred_2026, pred_2027 = recursive_2step_predict(final_model, 2026, all_values)

        results_list.append({
            "name": cfg["name"],
            "mae": round(test_mae, 3),
            "rmse": round(test_rmse, 3),
            "pred_2026": round(pred_2026, 2),
            "pred_2027": round(pred_2027, 2),
            "color": cfg["color"],
        })

        print(
            f"- {cfg['name']:<18} | Test MAE={test_mae:.4f} | Test RMSE={test_rmse:.4f} "
            f"| 2026: +{pred_2026:.2f}°C | 2027: +{pred_2027:.2f}°C"
        )

    output_payload = {
        "metadata": {
            "source": "NASA GISTEMP v4 (1880–2025)",
            "baseline": "1951–1980",
            "validation_method": "Rolling-Origin 2 bước (Test 2016–2025)",
        },
        "models": results_list,
    }

    out_file = OUTPUTS_DIR / "forecast_results.json"
    out_file.write_text(json.dumps(output_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã lưu mô hình vào '{MODELS_DIR}' và xuất kết quả tại '{out_file}'.")


if __name__ == "__main__":
    main()