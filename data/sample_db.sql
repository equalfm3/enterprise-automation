-- Sample e-commerce database schema for NL-to-SQL demos
-- Compatible with SQLite and PostgreSQL

CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    email VARCHAR(200) UNIQUE,
    revenue DECIMAL(12,2) DEFAULT 0,
    segment VARCHAR(50) DEFAULT 'standard',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    total DECIMAL(10,2) NOT NULL,
    status VARCHAR(20) DEFAULT 'pending',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY,
    name VARCHAR(200) NOT NULL,
    price DECIMAL(10,2) NOT NULL,
    category VARCHAR(50),
    stock_qty INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS order_items (
    id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity INTEGER NOT NULL DEFAULT 1,
    unit_price DECIMAL(10,2) NOT NULL
);

-- Sample data
INSERT INTO customers (id, name, email, revenue, segment) VALUES
    (1, 'Acme Corp', 'acme@example.com', 150000.00, 'enterprise'),
    (2, 'Beta LLC', 'beta@example.com', 89000.00, 'mid-market'),
    (3, 'Gamma Inc', 'gamma@example.com', 210000.00, 'enterprise'),
    (4, 'Delta Co', 'delta@example.com', 45000.00, 'standard'),
    (5, 'Epsilon Ltd', 'epsilon@example.com', 320000.00, 'enterprise');

INSERT INTO orders (id, customer_id, total, status) VALUES
    (1, 1, 5000.00, 'completed'),
    (2, 1, 3000.00, 'completed'),
    (3, 2, 7500.00, 'pending'),
    (4, 3, 12000.00, 'completed'),
    (5, 5, 25000.00, 'completed'),
    (6, 4, 2000.00, 'cancelled');

INSERT INTO products (id, name, price, category, stock_qty) VALUES
    (1, 'Widget A', 29.99, 'electronics', 500),
    (2, 'Gadget B', 149.99, 'electronics', 200),
    (3, 'Tool C', 59.99, 'hardware', 350),
    (4, 'Part D', 9.99, 'components', 1000);

INSERT INTO order_items (id, order_id, product_id, quantity, unit_price) VALUES
    (1, 1, 1, 100, 29.99),
    (2, 1, 2, 10, 149.99),
    (3, 2, 3, 50, 59.99),
    (4, 4, 2, 80, 149.99),
    (5, 5, 1, 500, 29.99),
    (6, 5, 4, 1000, 9.99);
