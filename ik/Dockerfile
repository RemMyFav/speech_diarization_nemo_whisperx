# Use the official Python image
FROM python:3.10-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the function code
COPY main.py .

# Set the entrypoint to the functions framework
ENV FUNCTION_TARGET=trigger_api_gateway
ENV FUNCTION_SIGNATURE_TYPE=cloudevent

# Start the Functions Framework
CMD ["functions-framework", "--port=8080"]
