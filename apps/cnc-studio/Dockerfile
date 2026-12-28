# CNC Studio on Plint. Upstream app as-is; this file, .dockerignore and what the README calls ours are Plint's.
# Python sits beside Node for cad/read.py (Fusion and DXF files); buildf3d has wheels for glibc only, so no Alpine.
FROM node:22-slim AS node
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev && npm cache clean --force

FROM python:3.13-slim
# a font, so that texts in a DXF show in its picture
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core && useradd -u 1000 -m node
COPY --from=node /usr/local/bin/node /usr/local/bin/node
WORKDIR /app
COPY cad/requirements.txt ./cad/
RUN pip install --no-cache-dir -r cad/requirements.txt
COPY --from=node /app/node_modules ./node_modules
COPY package.json package-lock.json ./
COPY server.js ./
COPY agent.js ./
COPY agent ./agent
COPY prompts ./prompts
COPY public ./public
COPY cad ./cad
ENV HOST=0.0.0.0 PORT=5178 NODE_ENV=production
USER node
EXPOSE 5178
CMD ["node", "server.js"]
