
FROM python:3.10-slim

# Set the working directory inside the container
WORKDIR /app

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the complete project into the container
COPY . .

# Make Streamlit available on Render's port
EXPOSE 10000

# Start the Streamlit application
CMD ["sh", "-c", "streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-10000}"]