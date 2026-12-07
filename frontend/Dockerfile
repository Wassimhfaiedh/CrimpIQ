FROM node:22-slim

LABEL org.opencontainers.image.source="https://github.com/Wassimhfaiedh/CrimpIQ"

WORKDIR /app

COPY package*.json ./

RUN npm ci

COPY . .

RUN npm run build

EXPOSE 3000

CMD ["npm", "run", "start", "--", "--hostname", "0.0.0.0"]