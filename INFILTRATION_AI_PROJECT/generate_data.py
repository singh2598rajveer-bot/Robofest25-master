import pandas as pd
import numpy as np

# Set a random seed for reproducible results
np.random.seed(42)

# Define the number of records
num_rows = 2000

# 1. Generate Coordinates 
# Centered around a hypothetical mountainous border region (e.g., Lat: 34.0-35.0, Lon: 74.0-75.0)
latitudes = np.random.uniform(34.0, 35.0, num_rows)
longitudes = np.random.uniform(74.0, 75.0, num_rows)

# 2. Define and generate categorical features
terrains = ['Mountain', 'Forest', 'River', 'Valley']
weathers = ['Clear', 'Fog', 'Rain', 'Snow']
seasons = ['Summer', 'Winter', 'Monsoon', 'Spring']

terrain_data = np.random.choice(terrains, num_rows)
weather_data = np.random.choice(weathers, num_rows)
season_data = np.random.choice(seasons, num_rows)

# 3. Correlate Risk_Level with conditions
# We establish a base probability and adjust it using modifiers
base_prob = 0.35

# Modifiers increase or decrease the likelihood of an infiltration event (Risk = 1)
# Forests and valleys provide cover/access, while rivers are natural obstacles
terrain_modifiers = {'Forest': 0.25, 'Valley': 0.15, 'Mountain': -0.10, 'River': -0.25}

# Fog and rain provide visual/auditory cover
weather_modifiers = {'Fog': 0.30, 'Rain': 0.15, 'Snow': -0.10, 'Clear': -0.20}

# Summer allows easier passage; winter blocks passes with snow
season_modifiers = {'Summer': 0.15, 'Spring': 0.05, 'Monsoon': -0.05, 'Winter': -0.20}

risk_probs = []
for i in range(num_rows):
    # Calculate the specific probability for this row's conditions
    prob = base_prob
    prob += terrain_modifiers[terrain_data[i]]
    prob += weather_modifiers[weather_data[i]]
    prob += season_modifiers[season_data[i]]
    
    # Clamp the probability to ensure it stays strictly between a 5% and 95% chance
    prob = max(0.05, min(0.95, prob))
    risk_probs.append(prob)

# 4. Generate the final 0 or 1 Risk_Level based on the calculated probabilities
# Using a binomial distribution allows randomness while strictly adhering to the weighted probability
risk_levels = [np.random.binomial(1, p) for p in risk_probs]

import os # Make sure to add this at the very top of your file!
import pandas as pd
import numpy as np

# ... [All your previous code for generating data stays exactly the same] ...

# 5. Create the DataFrame
df = pd.DataFrame({
    'Latitude': np.round(latitudes, 6),
    'Longitude': np.round(longitudes, 6),
    'Terrain_Type': terrain_data,
    'Weather': weather_data,
    'Season': season_data,
    'Risk_Level': risk_levels
})

# 6. Export to CSV (BULLETPROOF METHOD)
# Find the exact folder where this Python script is located
script_directory = os.path.dirname(os.path.abspath(__file__))

# Attach the filename to that exact folder path
output_filename = os.path.join(script_directory, 'historical_data.csv')

df.to_csv(output_filename, index=False)
 
print(f"Success! Your file was saved exactly here:\n{output_filename}")



