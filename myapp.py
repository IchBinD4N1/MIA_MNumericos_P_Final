import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.title("Gradient Descent desde cero 📉")

st.sidebar.header("Hiperparámetros")

learning_rate = st.sidebar.slider("Learning Rate", 0.0001, 0.1, 0.01, step=0.0001)
epochs = st.sidebar.slider("Épocas", 10, 500, 100)

# Generar datos sintéticos
np.random.seed(42)
X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X + np.random.randn(100, 1)

# Inicializar parámetros
m = len(X)
theta_0 = 0
theta_1 = 0

loss_history = []

# Gradient Descent
for _ in range(epochs):
    y_pred = theta_0 + theta_1 * X
    
    error = y_pred - y
    
    loss = (1 / (2 * m)) * np.sum(error ** 2)
    loss_history.append(loss)
    
    # Gradientes
    d_theta_0 = (1 / m) * np.sum(error)
    d_theta_1 = (1 / m) * np.sum(error * X)
    
    # Actualización
    theta_0 -= learning_rate * d_theta_0
    theta_1 -= learning_rate * d_theta_1

# Mostrar parámetros finales
st.write("### Parámetros finales")
st.write(f"θ0 (intercepto): {theta_0:.4f}")
st.write(f"θ1 (pendiente): {theta_1:.4f}")

# Gráfica de pérdida
st.write("### Evolución de la pérdida")

fig1, ax1 = plt.subplots()
ax1.plot(loss_history)
ax1.set_xlabel("Épocas")
ax1.set_ylabel("Pérdida (MSE)")
ax1.set_title("Curva de pérdida")
st.pyplot(fig1)

# Gráfica de datos y recta ajustada
st.write("### Ajuste del modelo")

fig2, ax2 = plt.subplots()
ax2.scatter(X, y, label="Datos")
ax2.plot(X, theta_0 + theta_1 * X, color="red", label="Modelo")
ax2.set_title("Regresión Lineal con Gradient Descent")
ax2.legend()
st.pyplot(fig2)