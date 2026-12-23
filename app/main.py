from fastapi import FastAPI, HTTPException
from app.schemas import ShipmentRequest, RiskAssessmentResponse
from app.agent import SupplyChainAgent
import os

app = FastAPI(
    title="Autonomous Supply Chain Risk Platform",
    description="AI-powered multi-modal supply chain risk assessment and contract compliance engine.",
    version="1.0.0"
)

agent = SupplyChainAgent()

@app.get("/")
def read_root():
    return {"status": "Active", "message": "Autonomous Supply Chain Risk Platform API is running successfully!"}

@app.post("/assess-risk", response_model=RiskAssessmentResponse)
def assess_shipment_risk(request: ShipmentRequest):
    """Evaluates shipment risk using XGBoost, PyTorch Vision, and Qdrant RAG."""
    try:
        data = {
            "lead_time_days": request.lead_time_days,
            "historical_delay_rate": request.historical_delay_rate,
            "order_value": request.order_value,
            "port_congestion_index": request.port_congestion_index,
            "supplier_credit_score": request.supplier_credit_score,
            "image_path": request.image_path
        }
        
        result = agent.evaluate_shipment(data)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) 