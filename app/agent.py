from app.dl_vision import VisionAnomalyDetector
from app.ml_model import TabularRiskPredictor
from app.rag_engine import ContractRAGRetriever


class SupplyChainAgent:
    def __init__(self):
        self.ml_predictor = TabularRiskPredictor()
        self.vision_detector = VisionAnomalyDetector()
        self.rag_retriever = ContractRAGRetriever()

    def evaluate_shipment(self, data: dict) -> dict:
        """Orchestrates ML prediction, Vision anomaly detection, and RAG contract retrieval."""
        print("DEBUG INPUT:", data, flush=True)

        # 1. XGBoost Tabular Risk
        delay_prob = self.ml_predictor.predict_delay_risk(
            lead_time=data["lead_time_days"],
            delay_rate=data["historical_delay_rate"],
            order_value=data["order_value"],
            congestion=data["port_congestion_index"],
            credit_score=data["supplier_credit_score"],
        )

        # 2. PyTorch Vision Analysis
        image_path = data.get("image_path") or "data/sample_images/port_sample.jpg"
        visual_score = self.vision_detector.analyze_port_image(image_path)

        print(
            "DEBUG SCORES:",
            {
                "delay_prob": delay_prob,
                "visual_score": visual_score,
                "image_path": image_path,
            },
            flush=True,
        )

        # 3. Combined Risk Score
        final_risk = round((delay_prob * 0.6) + (visual_score * 0.4), 2)

        # 4. RAG Contract Clause Retrieval
        query = (
            f"delay penalty SLA breach port congestion "
            f"lead_time={data['lead_time_days']} delay_rate={data['historical_delay_rate']} "
            f"congestion={data['port_congestion_index']}"
        )
        penalties = self.rag_retriever.retrieve_penalties(query)

        # 5. Intelligent Agent Recommendation
        if final_risk > 0.7:
            recommendation = (
                "HIGH RISK: Activate backup shipping lanes immediately "
                "and enforce Clause 14.2 penalties."
            )
        elif final_risk > 0.4:
            recommendation = (
                "MODERATE RISK: Monitor shipment closely and notify supplier "
                "regarding potential delays."
            )
        else:
            recommendation = (
                "LOW RISK: Shipment is on track. Proceed with standard "
                "logistics protocol."
            )

        return {
            "tabular_delay_probability": round(delay_prob, 2),
            "visual_congestion_score": visual_score,
            "final_risk_score": final_risk,
            "relevant_sla_penalties": penalties,
            "agent_recommendation": recommendation,
        }