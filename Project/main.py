import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
FIGURES_DIR = APP_DIR / "figures"


@st.cache_resource
def load_artifacts():
	model = joblib.load(MODELS_DIR / "lgbm_tuned.pkl")
	with open(MODELS_DIR / "model_metadata.json", "r") as f:
		meta = json.load(f)
	feature_names = meta.get("feature_names", [])
	return model, meta, feature_names


def prepare_input_dataframe(df, feature_names):
	df = df.copy()
	for col in feature_names:
		if col not in df.columns:
			df[col] = 0
	df = df[feature_names]
	return df


def build_quick_input(base):
	df = pd.DataFrame([base])

	# Derived features to align with training pipeline
	df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
	df["TotalBathrooms"] = (
		df["FullBath"] + 0.5 * df["HalfBath"] + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"]
	)
	df["TotalPorchSF"] = (
		df["OpenPorchSF"] + df["EnclosedPorch"] + df["3SsnPorch"] + df["ScreenPorch"]
	)
	df["IndoorSF"] = df["TotalSF"] + df["GarageArea"]
	df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
	df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
	df["IsRemodeled"] = (df["YearBuilt"] != df["YearRemodAdd"]).astype(int)
	df["IsNewHouse"] = (df["YrSold"] == df["YearBuilt"]).astype(int)
	df["GarageAge"] = df["YrSold"] - df["GarageYrBlt"].replace(0, np.nan).fillna(df["YearBuilt"])
	df["QualArea"] = df["OverallQual"] * df["GrLivArea"]
	df["QualTotalSF"] = df["OverallQual"] * df["TotalSF"]
	df["CondArea"] = df["OverallCond"] * df["GrLivArea"]
	df["QualCond"] = df["OverallQual"] + df["OverallCond"]
	df["LotFrontageRatio"] = df["LotFrontage"] / (df["LotArea"] + 1)
	df["LivAreaRatio"] = df["GrLivArea"] / (df["TotalSF"] + 1)
	df["AccessibilityScore"] = df["num_amenities_1km"] / (df["dist_cbd_km"] + 1)
	df["EducationProximity"] = 1 / (df["dist_school_km"] + 0.1)
	df["HealthProximity"] = 1 / (df["dist_hospital_km"] + 0.1)
	df["SocioEconScore"] = (
		df["green_space_pct"] * 0.3
		+ df["num_amenities_1km"] * 0.4
		+ df["AccessibilityScore"] * 0.3
	)
	df["MacroAffordability"] = df["cpi_index"] / (df["mortgage_rate_30yr"] + 1)
	df["HPI_Adj_Area"] = df["hpi_index"] * df["GrLivArea"] / 100
	df["HasPool"] = (df["PoolArea"] > 0).astype(int)
	df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
	df["HasBasement"] = (df["TotalBsmtSF"] > 0).astype(int)
	df["Has2ndFloor"] = (df["2ndFlrSF"] > 0).astype(int)
	df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
	df["HasFence"] = 0

	return df


def format_currency(value):
	return f"${value:,.0f}"


st.set_page_config(page_title="Housing Price Predictor", layout="wide")

st.title("Housing Price Predictor")
st.write(
	"Predict house prices using the trained stacking ensemble model. "
	"For best accuracy, upload a fully prepared feature CSV that matches the training schema."
)

model, meta, feature_names = load_artifacts()

with st.expander("Model details"):
	st.json(
		{
			"best_model": meta.get("best_model"),
			"best_rmsle": meta.get("best_rmsle"),
			"best_mape": meta.get("best_mape"),
			"features": len(feature_names),
		}
	)

tab_upload, tab_quick = st.tabs(["Upload CSV", "Quick Estimate"])

with tab_upload:
	st.subheader("Upload prepared features")
	st.caption("CSV must include the exact feature columns used during training.")
	uploaded = st.file_uploader("Upload CSV", type=["csv"])

	template_df = pd.DataFrame(columns=feature_names)
	st.download_button(
		"Download feature template",
		data=template_df.to_csv(index=False).encode("utf-8"),
		file_name="feature_template.csv",
		mime="text/csv",
	)

	if uploaded is not None:
		input_df = pd.read_csv(uploaded)
		input_df = input_df.drop(columns=[c for c in ["SalePrice", "Id"] if c in input_df.columns])
		input_df = prepare_input_dataframe(input_df, feature_names)
		preds = model.predict(input_df.values.astype(np.float32))
		prices = np.expm1(preds)
		results = input_df.copy()
		results["PredictedPrice"] = prices

		st.success("Predictions generated.")
		st.dataframe(results[["PredictedPrice"]].head(20))
		st.download_button(
			"Download predictions",
			data=results[["PredictedPrice"]].to_csv(index=False).encode("utf-8"),
			file_name="predictions.csv",
			mime="text/csv",
		)

with tab_quick:
	st.subheader("Quick estimate (defaults for advanced features)")
	st.caption("This mode uses defaults for categorical and external features; results are approximate.")

	col1, col2, col3 = st.columns(3)
	with col1:
		overall_qual = st.slider("OverallQual", 1, 10, 6)
		overall_cond = st.slider("OverallCond", 1, 10, 5)
		gr_liv_area = st.number_input("GrLivArea (sqft)", min_value=300, max_value=6000, value=1500)
		lot_area = st.number_input("LotArea (sqft)", min_value=1000, max_value=30000, value=9000)
		lot_frontage = st.number_input("LotFrontage (ft)", min_value=20, max_value=300, value=70)
	with col2:
		year_built = st.number_input("YearBuilt", min_value=1870, max_value=2026, value=1975)
		year_remod = st.number_input("YearRemodAdd", min_value=1870, max_value=2026, value=2000)
		yr_sold = st.number_input("YrSold", min_value=2006, max_value=2010, value=2009)
		mo_sold = st.number_input("MoSold", min_value=1, max_value=12, value=6)
		total_bsmt = st.number_input("TotalBsmtSF", min_value=0, max_value=4000, value=900)
	with col3:
		first_flr = st.number_input("1stFlrSF", min_value=300, max_value=3000, value=1000)
		second_flr = st.number_input("2ndFlrSF", min_value=0, max_value=2000, value=300)
		garage_area = st.number_input("GarageArea", min_value=0, max_value=1500, value=500)
		garage_cars = st.number_input("GarageCars", min_value=0, max_value=5, value=2)
		fireplaces = st.number_input("Fireplaces", min_value=0, max_value=4, value=1)

	with st.expander("Optional extras"):
		full_bath = st.number_input("FullBath", min_value=0, max_value=4, value=2)
		half_bath = st.number_input("HalfBath", min_value=0, max_value=2, value=1)
		bsmt_full_bath = st.number_input("BsmtFullBath", min_value=0, max_value=2, value=1)
		bsmt_half_bath = st.number_input("BsmtHalfBath", min_value=0, max_value=1, value=0)
		bedroom_abv = st.number_input("BedroomAbvGr", min_value=1, max_value=8, value=3)
		kitchen_abv = st.number_input("KitchenAbvGr", min_value=1, max_value=3, value=1)
		tot_rooms = st.number_input("TotRmsAbvGrd", min_value=2, max_value=14, value=7)
		open_porch = st.number_input("OpenPorchSF", min_value=0, max_value=800, value=50)
		enclosed_porch = st.number_input("EnclosedPorch", min_value=0, max_value=500, value=0)
		screen_porch = st.number_input("ScreenPorch", min_value=0, max_value=400, value=0)
		three_ssn = st.number_input("3SsnPorch", min_value=0, max_value=400, value=0)
		pool_area = st.number_input("PoolArea", min_value=0, max_value=800, value=0)

	if st.button("Predict price"):
		base = {
			"MSSubClass": 20,
			"LotFrontage": lot_frontage,
			"LotArea": lot_area,
			"OverallQual": overall_qual,
			"OverallCond": overall_cond,
			"YearBuilt": year_built,
			"YearRemodAdd": year_remod,
			"MasVnrArea": 0,
			"BsmtFinSF1": total_bsmt * 0.6,
			"BsmtFinSF2": 0,
			"BsmtUnfSF": total_bsmt * 0.4,
			"TotalBsmtSF": total_bsmt,
			"1stFlrSF": first_flr,
			"2ndFlrSF": second_flr,
			"LowQualFinSF": 0,
			"GrLivArea": gr_liv_area,
			"BsmtFullBath": bsmt_full_bath,
			"BsmtHalfBath": bsmt_half_bath,
			"FullBath": full_bath,
			"HalfBath": half_bath,
			"BedroomAbvGr": bedroom_abv,
			"KitchenAbvGr": kitchen_abv,
			"TotRmsAbvGrd": tot_rooms,
			"Fireplaces": fireplaces,
			"GarageYrBlt": year_built,
			"GarageCars": garage_cars,
			"GarageArea": garage_area,
			"WoodDeckSF": 0,
			"OpenPorchSF": open_porch,
			"EnclosedPorch": enclosed_porch,
			"3SsnPorch": three_ssn,
			"ScreenPorch": screen_porch,
			"PoolArea": pool_area,
			"MiscVal": 0,
			"MoSold": mo_sold,
			"YrSold": yr_sold,
			"dist_school_km": 1.5,
			"dist_hospital_km": 2.5,
			"dist_cbd_km": 5.0,
			"num_amenities_1km": 8,
			"green_space_pct": 25.0,
			"mortgage_rate_30yr": 5.5,
			"cpi_index": 105.0,
			"hpi_index": 90.0,
		}

		input_df = build_quick_input(base)
		input_df = prepare_input_dataframe(input_df, feature_names)
		pred = model.predict(input_df.values.astype(np.float32))[0]
		price = float(np.expm1(pred))
		st.metric("Estimated price", format_currency(price))

# st.subheader("Figures")
# if FIGURES_DIR.exists():
# 	fig_paths = sorted(p for p in FIGURES_DIR.glob("*.png"))
# 	cols = st.columns(3)
# 	for i, path in enumerate(fig_paths):
# 		with cols[i % 3]:
# 			st.image(str(path), caption=path.name, use_container_width=True)
