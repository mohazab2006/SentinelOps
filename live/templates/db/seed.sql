CREATE ROLE app LOGIN;
CREATE DATABASE app;
\c app
CREATE TABLE orders (id integer PRIMARY KEY, amount integer NOT NULL);
INSERT INTO orders SELECT n, n FROM generate_series(1, 100) AS n;
GRANT SELECT ON orders TO app;
