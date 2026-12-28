# LLM/prompt_builder.py

from typing import Dict, Any, List, Optional
import json


class PromptBuilder:

    @staticmethod
    def build_report_prompt(patient_data: Dict[str, Any],
                            retrieved_knowledge: str = "") -> str:
        system = (
            "You are a clinical AI assistant. Generate a concise, evidence-based clinical report "
            "based on the patient's predicted outcomes and treatment-effect estimates. "
         
        )
        user = "Patient data:\n"

        if 'embedding_summary' in patient_data:
            user += f"Patient profile: {patient_data['embedding_summary']}\n"

        pred_t = patient_data.get('predicted_outcome_treated',
                                  patient_data.get('response'))
        pred_c = patient_data.get('predicted_outcome_control')
        cate   = patient_data.get('cate')
        rel    = patient_data.get('relative_lift_pct')

        if pred_c is not None:
            user += f"Predicted outcome WITHOUT treatment: {pred_c:.3f}\n"
        if pred_t is not None:
            user += f"Predicted outcome WITH treatment:    {pred_t:.3f}\n"
        if cate is not None:
            user += f"Estimated treatment effect (CATE):   {cate:.3f}\n"
        if rel is not None:
            user += f"Relative change vs. no-treatment baseline: {rel:+.1f}%\n"

        if 'uncertainty' in patient_data:
            user += f"Model uncertainty (std): {patient_data['uncertainty']:.3f}\n"
        if 'confidence' in patient_data:
            user += f"Prediction confidence:   {patient_data['confidence']*100:.1f}%\n"

        anal = patient_data.get('analytics', {})
        if 'retrieved_knowledge' in anal and anal['retrieved_knowledge']:
            user += "\nRetrieved knowledge:\n" + str(anal['retrieved_knowledge']) + "\n"

        if patient_data.get('retrieved_papers'):
            user += "\nRelevant literature:\n"
            for p in patient_data['retrieved_papers'][:3]:
                user += f"- {p.get('title', 'No title')}\n"

        user += (
            "\nGenerate a clinical report that:\n"
            "  1. States the predicted outcome WITHOUT and WITH treatment (in data units).\n"
            "  2. Reports the CATE in the same units.\n"
            "Do NOT multiply outcomes by 100; do NOT call them a percentage.\n"
        )
        return system + "\n\n" + user


    @staticmethod
    def build_multitarm_report_prompt(multiarm_data: Dict[str, Any],
                                  patient_summary: str = "") -> str:
        """Recommend a treatment arm for a NEW patient based solely on
        predicted outcomes. No 'vs reference arm' framing.
        """
        pot   = multiarm_data['potential_outcomes']
        names = multiarm_data['treatment_names']
        best  = multiarm_data['best_treatment']
        hib   = multiarm_data.get('higher_is_better', True)
        direction = "higher is better" if hib else "lower is better"

        system = (
            "You are a clinical AI assistant. For the NEW patient described "
            "below, each treatment arm has a model-predicted outcome. "
            "Recommend exactly ONE arm — the one with the best predicted outcome "
            f"({direction}). Report outcomes in the SAME units as the data; "
        )

        lines = []
        if patient_summary:
            lines.append(f"Patient profile: {patient_summary}")
            lines.append("")

        lines.append(
            f"Model-predicted outcome for THIS patient under each treatment arm "
            f"({direction}):"
        )
        for arm in sorted(pot):
            marker = "  <-- BEST" if arm == best else ""
            lines.append(f"  Arm {arm} ({names.get(arm, '?')}): "
                     f"predicted outcome = {pot[arm]:.4f}{marker}")

        lines.append("")
        lines.append(f"Best predicted arm for this patient: "
                     f"{best} ({names.get(best, '?')})")
        lines.append(f"Model uncertainty (std): {multiarm_data['uncertainty']:.4f}")

        if multiarm_data.get('arms_warning'):
            lines.append("")
            lines.append("CAVEAT: " + multiarm_data['arms_warning'] +
                     " Mention this caveat explicitly in the report.")

        lines.append("")
        lines.append(
            "Write a concise clinical report that:\n"
            "  1. Lists the predicted outcome for THIS patient under each arm "
            "(in data units).\n"
            "  2. Recommends the single best arm and briefly explains why.\n"
            "  3. Notes the uncertainty and any caveats.\n"
        )

        return system + "\n\n" + "\n".join(lines)


    @staticmethod
    def build_reasoning_prompt(patient_data: Dict[str, Any]) -> str:
        system = (
            "You are a clinical decision support system. Think step by step to reason "
            "about the patient's potential treatment response and causal effect."
        )
        user = (
            "Patient prediction data:\n"
            f"Predicted outcome under treatment: "
            f"{patient_data.get('predicted_outcome_treated', patient_data.get('response', 0.0)):.3f}\n"
            f"Predicted outcome under control:   "
            f"{patient_data.get('predicted_outcome_control', 0.0):.3f}\n"
            f"CATE: {patient_data.get('cate', 0.0):.3f}\n"
            "Please provide step-by-step reasoning to explain the CATE and its "
            "clinical implications."
        )
        return system + "\n\n" + user

    @staticmethod
    def build_dataset_learning_prompt(dataset_stats: Dict[str, Any]) -> str:
        system = ("You are a medical data scientist. Summarise the key "
                  "characteristics of the dataset.")
        user = (f"Dataset profile:\n{json.dumps(dataset_stats, indent=2)}\n\n"
                "Provide a clear summary of the cohort and its main findings.")
        return system + "\n\n" + user

    @staticmethod
    def build_clinical_reasoning_prompt(query: str, context: str) -> str:
        system = ("You are a clinical reasoning assistant. Use the provided "
                  "context to answer the query.")
        return f"{system}\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"
    
    @staticmethod
    def build_decision_matrix_prompt(patient_data, cate_data, rag_context):
        system = "You are an expert clinical AI. Generate an Evidence-Based Decision Matrix."
        user = f"""
        Patient Data: {patient_data}
    
        Causal Analysis: {cate_data}
    
        Retrived Evidence:
        - Similar Patients: {rag_context['similar_patients']}
        - Literature: {rag_context['literature']}
        - Medical Warnings: {rag_context['constraints']}
    
        Task: Recommend the best treatment. 
        """
        return system + "\n\n" + user