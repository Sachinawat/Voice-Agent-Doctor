# Dockerfile

# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container
COPY requirements.txt .

# --- START: MODIFIED SECTION ---
# Update package lists and install system dependencies for audio
# curl is for the healthcheck, libsndfile1 is for audio processing
RUN apt-get update && apt-get install -y curl libsndfile1 && rm -rf /var/lib/apt/lists/*
# --- END: MODIFIED SECTION ---

# Install Python packages
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code into the container
COPY . .

# Expose the port Streamlit runs on
EXPOSE 8501

# Set the healthcheck to ensure the app is running
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

# Command to run the app when the container launches
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]