# Predicción Lineal con TensorFlow.js

## Descripción del Proyecto

Este proyecto es una aplicación web interactiva que utiliza **TensorFlow.js** para entrenar un modelo secuencial de Machine Learning directamente en el navegador.
El objetivo del modelo es aprender a predecir resultados basados en la fórmula matemática **y = 2x + 6**.

El sistema permite visualizar en tiempo real el progreso del entrenamiento mediante una barra de carga, mostrando la disminución de la pérdida (Loss) en cada época. Una vez que el modelo está entrenado, el usuario puede ingresar cualquier valor para la variable X y el sistema predecirá instantáneamente el valor correspondiente para Y.

## Arquitectura y Parámetros del Modelo

- **Tipo de modelo:** Secuencial (`tf.sequential()`).
- **Capas:** Una única capa densa (`dense`) con 1 neurona y forma de entrada de 1 dimensión (`[1]`).
- **Compilación:** - Función de pérdida (Loss): `meanSquaredError` (Error Cuadrático Medio).
  - Optimizador: `sgd` (Descenso de Gradiente Estocástico).
- **Datos de Entrenamiento:** 9 muestras de valores partiendo desde X = -6. Formato de tensor: `[9, 1]`.
- **Épocas (Epochs):** 700 iteraciones (superando el requisito mínimo de 350).

## Estructura del Código

El proyecto consta de tres archivos principales:

1. `index.html`: Define la estructura visual y la interfaz de usuario, incluyendo llamadas al CDN de TensorFlow.js.
2. `styles.css`: Contiene el diseño y la paleta de colores.
3. `index.js`: Contiene la lógica central del modelo, las llamadas asíncronas para el entrenamiento y las funciones para capturar los inputs del usuario para realizar predicciones.

## Cómo usar la aplicación

Dado que toda la lógica se ejecuta en el cliente (navegador web), no se requiere levantar ningún servidor backend ni instalar librerías locales.

1. Abre el archivo `index.html` en cualquier navegador web moderno.
2. Haz clic en el botón **"▶ Empezar Entrenamiento"**.
3. Observa la barra de progreso mientras el modelo recorre las épocas de entrenamiento.
4. Una vez finalizado (el estado cambiará a "Listo ✓"), ingresa un número en la caja de texto.
5. Haz clic en **"Predecir"** o presiona la tecla "Enter" para ver el valor proyectado por el algoritmo en base a lo aprendido.
