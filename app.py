import os
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and data
model = None
dataset_options = {}

def try_clean_numeric_like(series, min_ratio=0.9):
    s = series.astype(str).fillna("")
    cleaned = s.str.replace(r'[^0-9.\-]', '', regex=True)
    conv = pd.to_numeric(cleaned.replace('', np.nan), errors='coerce')
    valid_ratio = conv.notna().sum() / max(1, len(conv))
    return conv if valid_ratio >= min_ratio else series

def load_and_train_model():
    global model, dataset_options
    
    # Load CSV
    df = pd.read_csv('used_cars.csv')
    
    # Clean price column
    df["price"] = (
        df["price"].astype(str)
        .str.replace(r'[^0-9.\-]', '', regex=True)
        .replace('', np.nan)
    )
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    
    # Try to clean numeric-like columns
    for col in df.columns:
        if df[col].dtype == object and col != "price":
            df[col] = try_clean_numeric_like(df[col])
    
    df = df.dropna(subset=["price"]).reset_index(drop=True)
    
    # Extract unique values for dropdowns
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    for col in categorical_cols:
        if col != 'price':
            unique_vals = df[col].dropna().unique().tolist()
            dataset_options[col] = unique_vals[:200]  # Limit to 200 options
    
    # Detect column types
    all_cols = df.drop(columns=["price"]).columns.tolist()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "price"]
    categorical_cols = [c for c in all_cols if c not in numeric_cols]
    
    # Build preprocessing pipelines
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
        ("ohe", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            min_frequency=0.02
        ))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numeric_cols),
            ("cat", cat_pipeline, categorical_cols)
        ],
        remainder="drop"
    )
    
    # Prepare training data
    X = df.drop(columns=["price"])
    y = df["price"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )
    
    # Calculate optimal K
    optimal_k = int(np.sqrt(len(X_train)))
    optimal_k = max(3, min(optimal_k, 25))
    
    # Build and train pipeline
    pipe = Pipeline([
        ("pre", preprocessor),
        ("knn", KNeighborsRegressor(
            n_neighbors=optimal_k,
            weights="distance",
            p=2,
            algorithm="auto"
        ))
    ])
    
    pipe.fit(X_train, y_train)
    model = pipe
    
    print(f"✅ Model trained successfully! K={optimal_k}")
    print(f"📊 Dataset options extracted for {len(dataset_options)} fields")
    
    return X.columns.tolist()

# Load model on startup
feature_columns = load_and_train_model()

@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("index.html", "r", encoding="utf-8") as f:
        html_content = f.read()
    
    # Inject actual dataset options into HTML
    import json
    options_json = json.dumps(dataset_options)
    html_content = html_content.replace(
        'const datasetOptions = {',
        f'const datasetOptions = {options_json}; const datasetOptions_backup = {{'
    )
    
    return html_content

@app.post("/predict")
async def predict(request: Request):
    try:
        data = await request.json()
        
        # Create dataframe with correct column order
        input_df = pd.DataFrame([data])
        
        # Ensure all expected columns are present
        for col in feature_columns:
            if col not in input_df.columns:
                input_df[col] = None
        
        # Reorder columns to match training data
        input_df = input_df[feature_columns]
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        
        return JSONResponse({
            "predicted_price": float(prediction),
            "status": "success"
        })
        
    except Exception as e:
        return JSONResponse({
            "error": str(e),
            "status": "error"
        }, status_code=500)

@app.get("/options")
async def get_options():
    """Return available options for dropdowns"""
    return JSONResponse(dataset_options)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)



