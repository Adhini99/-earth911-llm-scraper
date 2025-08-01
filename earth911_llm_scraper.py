import requests
from bs4 import BeautifulSoup
import json
from transformers import pipeline

# Load zero-shot classification pipeline (open source alternative to OpenAI)
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

# Sample scraped facility data (mock)
scraped_facilities = [
    {
        "business_name": "Best Buy Electronics Recycling",
        "last_update_date": "2023-10-15",
        "street_address": "60 W 23rd St, New York, NY 10010",
        "raw_materials_text": "Computers, TVs, Mobile Phones, Cables, Small Appliances"
    },
    {
        "business_name": "Green Ewaste Recyclers",
        "last_update_date": "2023-09-20",
        "street_address": "123 Green St, Brooklyn, NY 11211",
        "raw_materials_text": "Laptops, Video Game Consoles, Printers, Rechargeable Batteries"
    },
    {
        "business_name": "Recycle NY Center",
        "last_update_date": "2023-08-02",
        "street_address": "45 E 34th St, New York, NY 10016",
        "raw_materials_text": "CRT Monitors, Smartphones, Household Batteries, Mercury Thermometers"
    }
]

# Labels for zero-shot classification
categories = {
    "Electronics": [
        "Computers, Laptops, Tablets", "Monitors, TVs", "Cell Phones, Smartphones",
        "Printers, Copiers, Fax Machines", "Audio/Video Equipment", "Gaming Consoles",
        "Small Appliances", "Computer Peripherals"
    ],
    "Batteries": [
        "Household Batteries", "Rechargeable Batteries", "Lithium-ion Batteries",
        "Button Batteries", "Power Tool Batteries", "E-bike Batteries", "Car Batteries"
    ],
    "Paint & Chemicals": [
        "Latex Paint", "Oil-based Paint", "Spray Paint", "Paint Thinners",
        "Household Cleaners", "Pool Chemicals", "Pesticides", "Automotive Fluids"
    ],
    "Medical Sharps": [
        "Needles", "Lancets", "Auto-injectors", "Insulin Pens", "Home Dialysis Equipment"
    ],
    "Textiles/Clothing": [
        "Clothing and Shoes", "Household Textiles", "Fabric Scraps", "Accessories"
    ],
    "Other Important Materials": [
        "Fluorescent Bulbs", "Mercury Thermometers", "Smoke Detectors",
        "Fire Extinguishers", "Propane Tanks", "Mattresses", "Large Appliances", "Construction Debris"
    ]
}

# Flatten all possible labels
all_labels = [item for sublist in categories.values() for item in sublist]

# Function to classify materials
def classify_materials(text):
    result = classifier(text, all_labels, multi_label=True)
    accepted = [label for label, score in zip(result["labels"], result["scores"]) if score > 0.3]
    matched_categories = set()
    for label in accepted:
        for cat, sub in categories.items():
            if label in sub:
                matched_categories.add(cat)
    return list(matched_categories), accepted

# Final output
final_output = []

for facility in scraped_facilities:
    cats, accepted = classify_materials(facility["raw_materials_text"])
    final_output.append({
        "business_name": facility["business_name"],
        "last_update_date": facility["last_update_date"],
        "street_address": facility["street_address"],
        "materials_category": cats,
        "materials_accepted": accepted
    })

# Output to JSON
print(json.dumps(final_output, indent=2))