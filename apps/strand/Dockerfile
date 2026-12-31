FROM node:22-slim
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev && npm cache clean --force
COPY server.js ./
COPY scripts/fetch-profiles.mjs ./scripts/
COPY prompts ./prompts
COPY public ./public
ENV HOST=0.0.0.0 PORT=5300 NODE_ENV=production
USER node
EXPOSE 5300
CMD ["node", "server.js"]
