# SwarmShield Demo Guide

Welcome to the SwarmShield demo. This guide will walk you through setting up and running the SwarmShield application.

## Introduction

SwarmShield is a system that detects and responds to cyber threats, like ransomware, in a cloud environment. It uses a team of AI agents that work together to identify and stop malicious activity before it can cause damage.

## Prerequisites

Before you begin, make sure you have the following installed:

*   Python 3.10 or higher
*   pip (Python package installer)

You will also need a Gemini API key to run the demo with the full capabilities of the AI agents.

## Installation

1.  **Clone the repository**

    If you have not already, clone the SwarmShield repository to your local machine.

2.  **Install dependencies**

    Open a terminal in the project's root directory and run the following command to install the required Python packages:

    ```bash
    pip install -r requirements.txt
    ```

    If you encounter any issues with the dependencies, you can try running the `fix_deps.sh` script (on macOS or Linux):

    ```bash
    ./fix_deps.sh
    ```

3.  **Set up your environment**

    Create a file named `.env` in the root directory of the project. Add your Gemini API key to this file, like so:

    ```
    GEMINI_API_KEY="your_gemini_api_key"
    ```

    Replace `"your_gemini_api_key"` with your actual Gemini API key.

## Running the Demo

To start the SwarmShield dashboard, open your terminal from the project's root directory and run the following command:

```bash
streamlit run dashboard.py
```

This will open the SwarmShield dashboard in a new tab in your web browser.

## Understanding the Dashboard

The SwarmShield dashboard gives you a real time view of the system's activity. Here is what you will see:

*   **Threat Alerts**: A list of potential threats that SwarmShield has identified. Each alert includes information like the threat type, probability, and recommended action.
*   **System Effectiveness**: Charts and graphs that show how well the system is performing. This includes metrics like the number of anomalies detected and the risk levels of the identified threats.
*   **Threat Types**: A breakdown of the different types of threats that have been detected.
*   **Log List**: A list of the logs that the system is analyzing.

## How it Works

SwarmShield uses a team of three AI agents to protect your system:

1.  **Detector Agent**: This agent is the first line of defense. It constantly monitors the system for any unusual activity. It is like a security guard that is always on the lookout for anything suspicious.

2.  **Simulator Agent**: When the Detector Agent finds something suspicious, it passes it on to the Simulator Agent. This agent runs simulations to figure out what kind of threat it might be and how likely it is to be a real attack.

3.  **Responder Agent**: Once the Simulator Agent has identified a potential threat, the Responder Agent steps in. It prioritizes the threats and suggests the best course of action to take, such as quarantining a file or blocking an IP address.

Together, these three agents work as a team to provide proactive protection against a wide range of cyber threats.
