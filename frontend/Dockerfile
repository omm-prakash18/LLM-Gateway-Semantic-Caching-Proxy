# syntax=docker/dockerfile:1
# Build the console with Node, serve the static files with nginx. Envoy routes "/" here and
# "/v1", "/admin" to the backend services, so the console and the API share one origin.
FROM node:20-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
# Local Docker stack: keep the dev key and admin token prefilled (never set this for public builds).
ARG VITE_DEV_DEFAULTS=1
RUN VITE_DEV_DEFAULTS=$VITE_DEV_DEFAULTS npm run build

FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
