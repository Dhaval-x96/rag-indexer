# Spring Boot API. Build context: the rag-assistant repo (../../rag-assistant from here).
# This file lives in rag-indexer so the rag-assistant repo stays untouched.
FROM maven:3.9-eclipse-temurin-17 AS build
WORKDIR /src
COPY pom.xml .
RUN mvn -B -q dependency:go-offline
COPY src ./src
RUN mvn -B -q package -DskipTests

FROM eclipse-temurin:17-jre
RUN useradd --create-home app
WORKDIR /app
COPY --from=build /src/target/*.jar app.jar
USER app
# Let the JVM size its heap from the container memory limit.
ENV JAVA_TOOL_OPTIONS="-XX:MaxRAMPercentage=75"
EXPOSE 8080
ENTRYPOINT ["java", "-jar", "app.jar"]
