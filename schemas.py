from enum import Enum
from typing import Union


class DataFrameName(str, Enum):
    CCS = "ccs"
    CLAIM_LINES = "claim_lines"
    PRESCRIPTION_DRUG = "prescription_drugs"


class CcsColumns(str, Enum):
    DIAG = "diag"
    DIAG_DESC = "diag_desc"
    CCS_1_DESC = "ccs_1_desc"
    CCS_2_DESC = "ccs_2_desc"
    CCS_3_DESC = "ccs_3_desc"


class ClaimLinesColumns(str, Enum):
    RECORD_ID = "record_id"
    MEMBER_ID = "member_id"
    DATE_SVC = "date_svc"
    DIAG1 = "diag1"


class PrescriptionDrugColumns(str, Enum):
    RECORD_ID = "record_id"
    MEMBER_ID = "member_id"
    DATE_SVC = "date_svc"
    NDC = "ndc"
    DRUG_CATEGORY = "drug_category"
    DRUG_GROUP = "drug_group"
    DRUG_CLASS = "drug_class"


ColumnLike = Union[str, Enum]