# api/dependencies.py
import os
from encoder.patient_encoder import PatientEncoder
from personalization.personalization_block import PersonalizationBlock
from personalization.causal_model import CausalModel
from memory.chroma_manager import ChromaManager
from LLM.report_generator import ReportGenerator
import torch

# Global singletons
_encoder = None
_personalization = None
_causal = None
_chroma = None
_qwen = None
_report_gen = None

def load_models():
    global _encoder, _personalization, _causal, _chroma, _qwen, _report_gen
    if _encoder is None:
        config = {'embed_dim': 768, 'fc_in_dim': 116, 'temporal_in_dim': 116, 'clinical_in_dim': 10}
        _encoder = PatientEncoder(config)
    if _personalization is None:
        config = {'embed_dim': 768, 'treatment_hidden': [512,256,128], 'control_num_experts': 6}
        _personalization = PersonalizationBlock(config)
        # load checkpoint
    if _causal is None:
        _causal = CausalModel(embed_dim=768)
        # load checkpoint
    if _chroma is None:
        _chroma = ChromaManager(persist_directory="./data/chroma_db")
    if _qwen is None:
       from LLM.groq_loader import GroqLoader
       _qwen = GroqLoader()  
    if _report_gen is None:
        _report_gen = ReportGenerator(_qwen)
    return _encoder, _personalization, _causal, _chroma, _qwen, _report_gen

def get_encoder():
    return load_models()[0]

def get_personalization():
    return load_models()[1]

def get_causal():
    return load_models()[2]

def get_chroma():
    return load_models()[3]

def get_qwen():
    return load_models()[4]

def get_report_generator():
    return load_models()[5]