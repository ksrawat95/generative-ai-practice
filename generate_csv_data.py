import csv
import random
from datetime import datetime, timedelta

def generate_data():
    # 1. Customers
    cities = ["New York", "Los Angeles", "Chicago", "Houston", "Miami", "Seattle", "Austin", "Boston"]
    tiers = ["Bronze", "Silver", "Gold", "Platinum"]
    first_names = ["James", "Mary", "Robert", "Patricia", "John", "Jennifer", "Michael", "Linda", "David", "Elizabeth", "William", "Barbara", "Richard", "Susan", "Joseph", "Jessica", "Thomas", "Sarah", "Charles", "Karen"]
    last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez"]
    
    customers = []
    for i in range(1, 101): # 100 customers
        customers.append({
            "customer_id": i,
            "name": f"{random.choice(first_names)} {random.choice(last_names)}",
            "city": random.choice(cities),
            "loyalty_tier": random.choice(tiers),
            "account_age_days": random.randint(10, 1500)
        })

    with open("csv_data/customers.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=customers[0].keys())
        writer.writeheader()
        writer.writerows(customers)

    # 2. Products
    categories = ["Electronics", "Home & Garden", "Apparel", "Sports"]
    products = []
    
    # Generate 50 products with detailed features
    for i in range(1, 51):
        cat = random.choice(categories)
        if cat == "Electronics":
            name = f"Quantum {random.choice(['Laptop', 'Smartphone', 'Headphones', 'Tablet', 'Monitor'])} {random.choice(['Pro', 'Max', 'Ultra', 'Lite'])}"
            desc = f"High performance {name.lower()} with AI capabilities, long battery life, and premium build quality."
            price = round(random.uniform(199.99, 1999.99), 2)
        elif cat == "Home & Garden":
            name = f"EcoSmart {random.choice(['Blender', 'Coffee Maker', 'Vacuum', 'Thermostat', 'Lawn Mower'])}"
            desc = f"Energy efficient {name.lower()} designed to automate your home life."
            price = round(random.uniform(49.99, 499.99), 2)
        elif cat == "Apparel":
            name = f"AeroFit {random.choice(['Jacket', 'Running Shoes', 'Compression Tights', 'Hoodie'])}"
            desc = f"Breathable, lightweight {name.lower()} built for extreme weather and comfort."
            price = round(random.uniform(29.99, 149.99), 2)
        else:
            name = f"Titan {random.choice(['Dumbbell Set', 'Yoga Mat', 'Treadmill', 'Tennis Racket'])}"
            desc = f"Durable, professional-grade {name.lower()} for serious athletes."
            price = round(random.uniform(19.99, 899.99), 2)
            
        products.append({
            "product_id": i,
            "product_name": name,
            "category": cat,
            "description": desc,
            "price": price,
            "stock_quantity": random.randint(0, 500)
        })

    with open("csv_data/products.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=products[0].keys())
        writer.writeheader()
        writer.writerows(products)

    # 3. Orders
    orders = []
    start_date = datetime(2025, 1, 1)
    
    for i in range(1, 501): # 500 orders
        customer = random.choice(customers)
        product = random.choice(products)
        order_date = start_date + timedelta(days=random.randint(0, 365), hours=random.randint(0, 23))
        
        # Add some logic to reviews (Gold/Platinum usually leave better reviews)
        base_score = random.randint(1, 5)
        if customer['loyalty_tier'] in ['Gold', 'Platinum'] and base_score < 3:
            base_score += 1
            
        # Write a text review based on score
        review_text = ""
        if base_score == 5: review_text = "Absolutely amazing product, fast shipping!"
        elif base_score == 4: review_text = "Good quality, but slightly overpriced."
        elif base_score == 3: review_text = "It works okay, nothing special."
        elif base_score == 2: review_text = "Broke after a week of use."
        elif base_score == 1: review_text = "Terrible. Do not buy this."
        
        orders.append({
            "order_id": i,
            "customer_id": customer["customer_id"],
            "product_id": product["product_id"],
            "order_date": order_date.strftime("%Y-%m-%d %H:%M"),
            "review_score": min(base_score, 5),
            "review_text": review_text
        })

    with open("csv_data/orders.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=orders[0].keys())
        writer.writeheader()
        writer.writerows(orders)
        
    print("Successfully generated 100 Customers, 50 Products, and 500 Orders!")

if __name__ == "__main__":
    generate_data()
