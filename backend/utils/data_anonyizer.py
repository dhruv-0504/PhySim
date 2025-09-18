import hashlib
import uuid
import re
from typing import Dict, Any, List, Optional
import pandas as pd
import logging
from datetime import datetime, timedelta

logger = logging.getLogger("PhySimAI.data_anonymizer")

class DataAnonymizer:
    """Anonymize personal data for GDPR compliance"""
    
    def __init__(self, salt: Optional[str] = None):
        self.salt = salt or str(uuid.uuid4())
    
    def hash_identifier(self, identifier: str) -> str:
        """Create consistent hash for identifiers"""
        return hashlib.sha256(f"{identifier}{self.salt}".encode()).hexdigest()[:16]
    
    def anonymize_user_session(self, session_id: str) -> str:
        """Anonymize user session ID"""
        return f"user_{self.hash_identifier(session_id)}"
    
    def anonymize_feedback_text(self, text: Optional[str]) -> Optional[str]:
        """Remove potentially identifying information from feedback text"""
        if not text:
            return text
        
        # Remove email addresses
        text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)
        
        # Remove phone numbers (basic patterns)
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '[PHONE]', text)
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '[URL]', text)
        
        return text
    
    def anonymize_dataframe(
        self, 
        df: pd.DataFrame,
        fields_to_anonymize: List[str] = None
    ) -> pd.DataFrame:
        """Anonymize a pandas DataFrame"""
        
        if fields_to_anonymize is None:
            fields_to_anonymize = ['user_session_id', 'feedback_text']
        
        df_anon = df.copy()
        
        for field in fields_to_anonymize:
            if field in df_anon.columns:
                if field == 'user_session_id':
                    df_anon[field] = df_anon[field].apply(self.anonymize_user_session)
                elif field == 'feedback_text':
                    df_anon[field] = df_anon[field].apply(self.anonymize_feedback_text)
                else:
                    # Generic string anonymization
                    df_anon[field] = df_anon[field].apply(
                        lambda x: f"anon_{self.hash_identifier(str(x))}" if pd.notna(x) else x
                    )
        
        return df_anon
    
    def get_anonymization_report(self, original_df: pd.DataFrame, anonymized_df: pd.DataFrame) -> Dict[str, Any]:
        """Generate report on anonymization process"""
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "original_records": len(original_df),
            "anonymized_records": len(anonymized_df),
            "fields_processed": [],
            "data_integrity_check": {}
        }
        
        # Check which fields were anonymized
        for col in original_df.columns:
            if col in anonymized_df.columns:
                original_unique = original_df[col].nunique()
                anon_unique = anonymized_df[col].nunique()
                
                if original_unique != anon_unique:
                    report["fields_processed"].append({
                        "field": col,
                        "original_unique_values": original_unique,
                        "anonymized_unique_values": anon_unique
                    })
        
        # Data integrity checks
        report["data_integrity_check"]["shape_preserved"] = original_df.shape == anonymized_df.shape
        report["data_integrity_check"]["column_count"] = len(anonymized_df.columns) == len(original_df.columns)
        
        return report

def anonymize_export_data(
    data: Dict[str, Any],
    anonymizer: Optional[DataAnonymizer] = None
) -> Dict[str, Any]:
    """Anonymize exported simulation data"""
    
    if anonymizer is None:
        anonymizer = DataAnonymizer()
    
    anon_data = data.copy()
    
    # Anonymize simulation info
    if 'simulation_info' in anon_data:
        sim_info = anon_data['simulation_info']
        if 'user_session_id' in sim_info:
            sim_info['user_session_id'] = anonymizer.anonymize_user_session(sim_info['user_session_id'])
    
    # Anonymize parameter changes
    if 'parameter_changes' in anon_data:
        for change in anon_data['parameter_changes']:
            # Keep parameter changes but remove timing patterns that could identify users
            if 'timestamp' in change:
                # Round timestamps to nearest hour to reduce precision
                timestamp = datetime.fromisoformat(change['timestamp'].replace('Z', '+00:00'))
                rounded_timestamp = timestamp.replace(minute=0, second=0, microsecond=0)
                change['timestamp'] = rounded_timestamp.isoformat()
    
    return anon_data
