"""Cloud API knowledge base: which ATT&CK tactic an API call can serve and how risky it is."""

TACTICS = [
    "initial_access",
    "execution",
    "persistence",
    "privilege_escalation",
    "defense_evasion",
    "credential_access",
    "discovery",
    "collection",
    "exfiltration",
    "impact",
]

TACTIC_INFO = {
    "initial_access": ("TA0001", "Initial access"),
    "execution": ("TA0002", "Execution"),
    "persistence": ("TA0003", "Persistence"),
    "privilege_escalation": ("TA0004", "Privilege escalation"),
    "defense_evasion": ("TA0005", "Defense evasion"),
    "credential_access": ("TA0006", "Credential access"),
    "discovery": ("TA0007", "Discovery"),
    "collection": ("TA0009", "Collection"),
    "exfiltration": ("TA0010", "Exfiltration"),
    "impact": ("TA0040", "Impact"),
    "other": ("-", "Other"),
}

# api -> (service, tactic or None, prior risk in [0, 1])
APIS = {
    "ConsoleLogin": ("signin", "initial_access", 0.15),
    "GetSessionToken": ("sts", "initial_access", 0.10),
    "AssumeRole": ("sts", None, 0.02),
    "GetCallerIdentity": ("sts", "discovery", 0.15),
    "ListBuckets": ("s3", "discovery", 0.10),
    "ListObjectsV2": ("s3", "discovery", 0.03),
    "GetBucketPolicy": ("s3", "discovery", 0.15),
    "GetObject": ("s3", "collection", 0.02),
    "PutObject": ("s3", None, 0.02),
    "CopyObject": ("s3", "impact", 0.10),
    "DeleteObject": ("s3", "impact", 0.10),
    "PutBucketPolicy": ("s3", "exfiltration", 0.50),
    "PutBucketVersioning": ("s3", "defense_evasion", 0.50),
    "DescribeInstances": ("ec2", "discovery", 0.03),
    "DescribeRegions": ("ec2", "discovery", 0.20),
    "RunInstances": ("ec2", "execution", 0.20),
    "TerminateInstances": ("ec2", "impact", 0.25),
    "CreateSnapshot": ("ec2", "collection", 0.20),
    "ModifySnapshotAttribute": ("ec2", "exfiltration", 0.60),
    "AuthorizeSecurityGroupIngress": ("ec2", "persistence", 0.30),
    "ListUsers": ("iam", "discovery", 0.15),
    "ListRoles": ("iam", "discovery", 0.10),
    "GetAccountAuthorizationDetails": ("iam", "discovery", 0.45),
    "CreateUser": ("iam", "persistence", 0.40),
    "CreateAccessKey": ("iam", "persistence", 0.40),
    "CreateLoginProfile": ("iam", "persistence", 0.45),
    "AttachUserPolicy": ("iam", "privilege_escalation", 0.50),
    "PutUserPolicy": ("iam", "privilege_escalation", 0.50),
    "UpdateAssumeRolePolicy": ("iam", "privilege_escalation", 0.60),
    "DescribeTrails": ("cloudtrail", "discovery", 0.10),
    "StopLogging": ("cloudtrail", "defense_evasion", 0.90),
    "DeleteTrail": ("cloudtrail", "defense_evasion", 0.95),
    "ListSecrets": ("secretsmanager", "discovery", 0.20),
    "GetSecretValue": ("secretsmanager", "credential_access", 0.25),
    "ScheduleKeyDeletion": ("kms", "impact", 0.80),
    "Decrypt": ("kms", None, 0.02),
    "Invoke": ("lambda", None, 0.01),
    "UpdateFunctionCode": ("lambda", "persistence", 0.15),
    "FilterLogEvents": ("logs", None, 0.01),
    "StartQueryExecution": ("athena", None, 0.01),
    "PutMetricData": ("cloudwatch", None, 0.01),
}

API_NAMES = list(APIS)


def service_of(api: str) -> str:
    return APIS[api][0]


def tactic_of(api: str) -> str:
    return APIS[api][1] or "other"


def risk_of(api: str) -> float:
    return APIS[api][2]


def tactic_label(tactic: str) -> str:
    return TACTIC_INFO.get(tactic, ("-", tactic))[1]


def tactic_id(tactic: str) -> str:
    return TACTIC_INFO.get(tactic, ("-", tactic))[0]
