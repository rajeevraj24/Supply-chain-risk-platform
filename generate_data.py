import os
import pandas as pd
from faker import Faker

fake = Faker()

def generate_supply_chain_dataset(num_rows=1000):
    print("Generating synthetic shipment dataset...")
    data = []
    for i in range(num_rows):
        lead_time = fake.random_int(min=5, max=30)
        delay_rate = round(fake.random.uniform(0.0, 0.5), 2)
        order_value = fake.random_int(min=1000, max=50000)
        port_congestion = round(fake.random.uniform(0.1, 1.0), 2)
        credit_score = fake.random_int(min=500, max=850)
        
        risk_score = (lead_time * 0.03) + (delay_rate * 1.2) + (port_congestion * 0.8)
        delayed_target = 1 if risk_score > 1.5 else 0
        
        data.append({
            "lead_time_days": lead_time,
            "historical_delay_rate": delay_rate,
            "order_value": order_value,
            "port_congestion_index": port_congestion,
            "supplier_credit_score": credit_score,
            "delayed_target": delayed_target
        })
        
    df = pd.DataFrame(data)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/supply_chain_data.csv", index=False)
    print("Dataset successfully saved to data/supply_chain_data.csv!")

def generate_sample_contract():
    print("Generating sample vendor SLA contract...")
    contract_text = """
    SERVICE LEVEL AGREEMENT (SLA) & VENDOR COMPLIANCE CONTRACT
    Vendor: Global Logistics Corp
    Clause 14.2: Penalty for Late Shipment. A 5% invoice deduction will be applied per day of unexcused delay beyond the agreed delivery window.
    Clause 18.1: Port Congestion Protocol. If port congestion index exceeds 0.70, mandatory backup shipping lanes must be activated within 24 hours.
    Clause 22.4: Force Majeure. Weather anomalies and natural disasters exempt suppliers from penalties provided formal notice is given within 12 hours.
    """
    os.makedirs("data/contracts", exist_ok=True)
    with open("data/contracts/contract_sample.txt", "w") as f:
        f.write(contract_text.strip())
    print("Sample contract successfully saved to data/contracts/contract_sample.txt!")

if __name__ == "__main__":
    generate_supply_chain_dataset()
    generate_sample_contract() 