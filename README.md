 Run the Docker Container
```bash
docker run -d --name medical-assistant-app -p 8000:8000 --env-file .env medical-assistant
```
The application will be available at: [http://localhost:8000](http://localhost:8000)

### Development with live reload

For development, start the container once with Docker Compose. The repository
is mounted into the container and Uvicorn reloads the app after code changes,
so rebuilding the image is not required for every edit.

```bash
docker compose up --build
```

After the first build, use `docker compose up` for later sessions. Stop it with
`Ctrl+C`; run `docker compose down` when you want to remove the container.

The application will be available at: [http://localhost:8000](http://localhost:8000)

