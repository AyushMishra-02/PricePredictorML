import os
import sys
import argparse
import pandas as pd
import numpy as np
from xgboost import XGBRegressor

MODEL_PATH = 'saved_models/xgboost_model.json'

def check_model():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found.")
        print("Please run 'python train.py' first to train and save the model.")
        sys.exit(1)

def get_interactive_inputs():
    print("=== California House Price Predictor - Interactive Mode ===")
    print("Please enter the following parameters to predict the house value:")
    
    try:
        med_inc = float(input("Median Income (in $10,000s, e.g., 8.3): "))
        house_age = float(input("Median House Age (e.g., 41): "))
        ave_rooms = float(input("Average Rooms per household (e.g., 6.9): "))
        ave_bedrms = float(input("Average Bedrooms per household (e.g., 1.0): "))
        population = float(input("Population in block group (e.g., 322): "))
        ave_occup = float(input("Average household occupancy (e.g., 2.5): "))
        latitude = float(input("Block Latitude (e.g., 37.88): "))
        longitude = float(input("Block Longitude (e.g., -122.23): "))
    except ValueError:
        print("Error: Invalid numerical input. Exiting.")
        sys.exit(1)
        
    return {
        'MedInc': med_inc,
        'HouseAge': house_age,
        'AveRooms': ave_rooms,
        'AveBedrms': ave_bedrms,
        'Population': population,
        'AveOccup': ave_occup,
        'Latitude': latitude,
        'Longitude': longitude
    }

def main():
    parser = argparse.ArgumentParser(description="Predict California House Prices using trained XGBoost model.")
    parser.add_argument('--medinc', type=float, help="Median Income in block group (in $10,000s)")
    parser.add_argument('--houseage', type=float, help="Median house age in block group")
    parser.add_argument('--averooms', type=float, help="Average number of rooms per household")
    parser.add_argument('--avebedrms', type=float, help="Average number of bedrooms per household")
    parser.add_argument('--population', type=float, help="Block group population")
    parser.add_argument('--aveoccup', type=float, help="Average number of household members")
    parser.add_argument('--latitude', type=float, help="Block group latitude")
    parser.add_argument('--longitude', type=float, help="Block group longitude")
    
    args = parser.parse_args()
    
    # Check if we should use CLI arguments or interactive mode
    cli_args_provided = all(v is not None for v in [
        args.medinc, args.houseage, args.averooms, args.avebedrms, 
        args.population, args.aveoccup, args.latitude, args.longitude
    ])
    
    check_model()
    
    if cli_args_provided:
        inputs = {
            'MedInc': args.medinc,
            'HouseAge': args.houseage,
            'AveRooms': args.averooms,
            'AveBedrms': args.avebedrms,
            'Population': args.population,
            'AveOccup': args.aveoccup,
            'Latitude': args.latitude,
            'Longitude': args.longitude
        }
    else:
        # Check if some CLI args were provided but not all
        any_arg_provided = any(v is not None for v in [
            args.medinc, args.houseage, args.averooms, args.avebedrms, 
            args.population, args.aveoccup, args.latitude, args.longitude
        ])
        if any_arg_provided:
            print("Warning: Some arguments were missing. Reverting to interactive mode.\n")
        inputs = get_interactive_inputs()
        
    # Perform automated feature engineering
    try:
        inputs['rooms_per_household'] = inputs['AveRooms'] / inputs['AveOccup']
        inputs['bedrooms_ratio'] = inputs['AveBedrms'] / inputs['AveRooms']
        inputs['population_per_household'] = inputs['Population'] / inputs['AveOccup']
    except ZeroDivisionError:
        print("Error: Average occupancy or average rooms cannot be zero.")
        sys.exit(1)
        
    # Print formatted input summary
    print("\nInput Features Summary:")
    print("-" * 50)
    for k, v in inputs.items():
        print(f"  {k:<30}: {v:.4f}")
    print("-" * 50)
    
    # Convert to DataFrame matching training format
    feature_cols = [
        'MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup',
        'Latitude', 'Longitude', 'rooms_per_household', 'bedrooms_ratio', 'population_per_household'
    ]
    df_pred = pd.DataFrame([inputs])[feature_cols]
    
    # Load model and predict
    print("Loading model and running inference...")
    model = XGBRegressor()
    model.load_model(MODEL_PATH)
    
    pred_val = model.predict(df_pred)[0]
    
    # Target value is in units of $100,000s
    pred_price_usd = pred_val * 100000.0
    
    print("\n" + "=" * 50)
    print(f"PREDICTED MEDIAN HOUSE VALUE: ${pred_price_usd:,.2f}")
    print("=" * 50)

if __name__ == '__main__':
    main()
