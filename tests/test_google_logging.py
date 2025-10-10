from google.cloud import logging_v2
import os
from dotenv import load_dotenv

load_dotenv()  # loads the .env file

# Apply the credential path from .env
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

project_id = os.getenv("GOOGLE_PROJECT_ID")

print("Using project:", project_id)
print("Using credentials file:", os.getenv("GOOGLE_APPLICATION_CREDENTIALS"))

try:
    client = logging_v2.LoggingServiceV2Client()

    request = logging_v2.ListLogEntriesRequest(
        resource_names=[f"projects/{project_id}"],
        page_size=3
    )

    entries = client.list_log_entries(request=request)
    for entry in entries:
        print("Log entry:", entry)
        break
    else:
        print("No logs found, but authentication succeeded!")

except Exception as e:
    print("Something went wrong:", e)
