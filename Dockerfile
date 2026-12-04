FROM leafsys1/tk-operator-platform:1.0.1
WORKDIR /opt/issuer
COPY --chmod=0444 app.py ./
COPY --chmod=0555 web/ ./web/
USER 28431:28431
ENTRYPOINT ["python","-m","uvicorn","app:app","--no-proxy-headers","--no-access-log","--ssl-keyfile","/issuer-keys/https.key","--ssl-certfile","/issuer-keys/https.crt"]
