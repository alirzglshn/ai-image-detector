c:\Users\Alireza\Projects\ai-image-detector\aidvenv\Scripts\activate


tree /f /a > project_tree.txt

docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build

docker compose logs -f api        # tail logs
docker compose down               # stop and remove the container
docker compose up --build         # rebuild after changing requirements.txt or the Dockerfile
docker compose exec api bash      # shell into the running container