import os
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# First, let's inspect the CSV file
@app.get("/inspect-csv")
async def inspect_csv():
    """Inspect the CSV file to understand its structure"""
    try:
        df = pd.read_csv('used_cars.csv')
        
        info = {
            "total_rows": len(df),
            "columns": df.columns.tolist(),
            "column_dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "first_5_rows": df.head().to_dict('records'),
            "price_column_stats": {},
        }
        
        # Find the price column
        price_cols = [col for col in df.columns if 'price' in col.lower()]
        if price_cols:
            for col in price_cols:
                try:
                    # Try to convert to numeric
                    cleaned = df[col].astype(str).str.replace(r'[^0-9.\-]', '', regex=True).replace('', np.nan)
                    numeric_col = pd.to_numeric(cleaned, errors='coerce')
                    
                    info["price_column_stats"][col] = {
                        "min": float(numeric_col.min()) if not numeric_col.isna().all() else None,
                        "max": float(numeric_col.max()) if not numeric_col.isna().all() else None,
                        "mean": float(numeric_col.mean()) if not numeric_col.isna().all() else None,
                        "median": float(numeric_col.median()) if not numeric_col.isna().all() else None,
                        "sample_values": numeric_col.dropna().head(10).tolist()
                    }
                except:
                    info["price_column_stats"][col] = "Could not parse as numeric"
        
        return JSONResponse(info)
    
    except Exception as e:
        return JSONResponse({
            "error": str(e),
            "message": "Make sure 'used_cars.csv' exists in the same directory as app.py"
        }, status_code=500)

@app.get("/", response_class=HTMLResponse)
async def read_root():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>CSV Inspector</title>
        <style>
            body {
                font-family: 'Courier New', monospace;
                padding: 20px;
                background: #1e1e1e;
                color: #d4d4d4;
            }
            .container {
                max-width: 1200px;
                margin: 0 auto;
                background: #252526;
                padding: 30px;
                border-radius: 8px;
            }
            h1 { color: #4ec9b0; }
            h2 { color: #569cd6; margin-top: 30px; }
            pre {
                background: #1e1e1e;
                padding: 15px;
                border-radius: 5px;
                overflow-x: auto;
                border-left: 3px solid #4ec9b0;
            }
            .button {
                background: #0e639c;
                color: white;
                padding: 10px 20px;
                border: none;
                border-radius: 5px;
                cursor: pointer;
                font-size: 16px;
                margin: 10px 5px;
            }
            .button:hover { background: #1177bb; }
            .success { color: #4ec9b0; }
            .error { color: #f48771; }
            .warning { color: #dcdcaa; }
            table {
                width: 100%;
                border-collapse: collapse;
                margin: 20px 0;
            }
            th, td {
                padding: 12px;
                text-align: left;
                border-bottom: 1px solid #3e3e3e;
            }
            th {
                background: #1e1e1e;
                color: #4ec9b0;
                font-weight: bold;
            }
            .loading {
                display: inline-block;
                width: 20px;
                height: 20px;
                border: 3px solid rgba(255,255,255,0.3);
                border-radius: 50%;
                border-top-color: #4ec9b0;
                animation: spin 1s linear infinite;
            }
            @keyframes spin {
                to { transform: rotate(360deg); }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🔍 CSV Inspector & Diagnostic Tool</h1>
            <p>This tool will help us identify the exact issue with your data.</p>
            
            <button class="button" onclick="inspectCSV()">📊 Inspect CSV File</button>
            
            <div id="results"></div>
        </div>

        <script>
            async function inspectCSV() {
                const resultsDiv = document.getElementById('results');
                resultsDiv.innerHTML = '<div class="loading"></div> Analyzing CSV file...';
                
                try {
                    const response = await fetch('/inspect-csv');
                    const data = await response.json();
                    
                    if (data.error) {
                        resultsDiv.innerHTML = `
                            <h2 class="error">❌ Error</h2>
                            <pre>${JSON.stringify(data, null, 2)}</pre>
                        `;
                        return;
                    }
                    
                    let html = '<h2 class="success">✅ CSV File Found!</h2>';
                    
                    // Basic info
                    html += `
                        <h2>📋 Basic Information</h2>
                        <table>
                            <tr><th>Total Rows</th><td>${data.total_rows}</td></tr>
                            <tr><th>Total Columns</th><td>${data.columns.length}</td></tr>
                        </table>
                    `;
                    
                    // Columns
                    html += '<h2>📊 Columns Found</h2><pre>' + data.columns.join('\\n') + '</pre>';
                    
                    // Price statistics
                    if (Object.keys(data.price_column_stats).length > 0) {
                        html += '<h2 class="warning">💰 Price Column Analysis (IMPORTANT!)</h2>';
                        for (const [col, stats] of Object.entries(data.price_column_stats)) {
                            if (typeof stats === 'string') {
                                html += `<p class="error">Column "${col}": ${stats}</p>`;
                            } else {
                                html += `
                                    <h3 class="success">Column: "${col}"</h3>
                                    <table>
                                        <tr><th>Minimum</th><td>${stats.min?.toFixed(2) || 'N/A'}</td></tr>
                                        <tr><th>Maximum</th><td>${stats.max?.toFixed(2) || 'N/A'}</td></tr>
                                        <tr><th>Average</th><td>${stats.mean?.toFixed(2) || 'N/A'}</td></tr>
                                        <tr><th>Median</th><td>${stats.median?.toFixed(2) || 'N/A'}</td></tr>
                                    </table>
                                    <p><strong>Sample values from this column:</strong></p>
                                    <pre>${stats.sample_values?.join('\\n') || 'N/A'}</pre>
                                `;
                            }
                        }
                        
                        html += `
                            <h2 class="warning">⚠️ DIAGNOSIS</h2>
                            <p>Check the price statistics above. The values should be:</p>
                            <ul>
                                <li>✅ In LAKHS (e.g., 5.5 for ₹5.5 Lakhs)</li>
                                <li>❌ NOT in Rupees (e.g., 550000)</li>
                                <li>❌ NOT in Crores (e.g., 0.055)</li>
                            </ul>
                            <p><strong>If the numbers look wrong (too high or too low), you need to convert them!</strong></p>
                        `;
                    }
                    
                    // First 5 rows
                    html += '<h2>👀 First 5 Rows</h2>';
                    html += '<pre>' + JSON.stringify(data.first_5_rows, null, 2) + '</pre>';
                    
                    // Recommendations
                    html += `
                        <h2>🎯 Next Steps</h2>
                        <ol>
                            <li>Look at the column names above - these are the EXACT names you need to use in column_mapping</li>
                            <li>Check if the price values are in Lakhs (they should be around 3-50 for most cars)</li>
                            <li>If prices are in Rupees (300000-5000000), you need to divide by 100000</li>
                            <li>Copy the exact column names and use them in the mapping</li>
                        </ol>
                    `;
                    
                    resultsDiv.innerHTML = html;
                    
                } catch (error) {
                    resultsDiv.innerHTML = `
                        <h2 class="error">❌ Error</h2>
                        <pre>${error.message}</pre>
                    `;
                }
            }
            
            // Auto-run on page load
            window.onload = inspectCSV;
        </script>
    </body>
    </html>
    """

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)