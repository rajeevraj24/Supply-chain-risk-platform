from pydantic import BaseModel
from typing import Optional, List

class ShipmentRequest(BaseModel):
    lead_time_days: float
    historical_delay_rate: float
    order_value: float
    port_congestion_index: float
    supplier_credit_score: float
    image_path: Optional[str] = "data/sample_images/port_sample.jpg"

class RiskAssessmentResponse(BaseModel):
    tabular_delay_probability: float
    visual_congestion_score: float
    final_risk_score: float
    relevant_sla_penalties: List[str]
    agent_recommendation: str 