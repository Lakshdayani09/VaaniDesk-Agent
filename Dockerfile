FROM python:3.12-slim

# India time, so "tomorrow" and opening hours are right.
ENV TZ=IST-5:30 PYTHONUNBUFFERED=1 HOST=0.0.0.0 DATA_DIR=/data

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# Do not run as the administrator (root) user.
RUN useradd --create-home app && mkdir /data && chown app /data
USER app

EXPOSE 8000
CMD ["python", "studio.py"]