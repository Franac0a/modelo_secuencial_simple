// Cantidad de veces que el modelo va a iterar sobre los datos de entrenamiento (épocas)
const EPOCHS = 700;
// Variable global para guardar nuestro modelo una vez que termine de entrenar
let trainedModel = null;

// Función asíncrona encargada de configurar, compilar y entrenar el modelo
const modeloSecuencial = async () => {
  // 1. Obtenemos referencias a los elementos de la interfaz de usuario (DOM)
  const trainBtn = document.getElementById("train-btn");
  const statusText = document.getElementById("status-text");
  const progress = document.getElementById("progress-fill");
  const badge = document.getElementById("model-badge");

  // 2. Preparamos la UI para el estado "Entrenando..." y deshabilitamos el botón
  trainBtn.disabled = true;
  badge.className = "badge badge-running";
  badge.textContent = "Entrenando...";

  // 3. Se inicializa el modelo usando una arquitectura secuencial
  const model = tf.sequential();

  // 4. Se define cuántas capas y neuronas va a poseer el modelo.
  // En este caso, usamos una capa densa (fully connected) con 1 neurona (units: 1)
  // y le decimos que la forma del dato de entrada es un array de 1 dimensión (inputShape: [1]).
  model.add(tf.layers.dense({ units: 1, inputShape: [1] }));

  // 5. Se prepara el modelo para el entrenamiento (fase de compilación).
  // loss: "meanSquaredError" evalúa qué tan lejos estamos de la respuesta real (error cuadrático medio).
  // optimizer: "sgd" (Descenso de Gradiente Estocástico) es el algoritmo que ajustará los pesos para mejorar el modelo.
  model.compile({ loss: "meanSquaredError", optimizer: "sgd" });

  // 6. Valores de entrada (xs) y salida esperada (ys) para aprender la función y = 2x + 6
  // Se envuelven en Tensores de 2 dimensiones: los arrays de números tienen forma de 9 filas y 1 columna [9, 1].
  const xs = tf.tensor2d([-6, -5, -4, -3, -2, -1, 0, 1, 2], [9, 1]);
  const ys = tf.tensor2d([-6, -4, -2, 0, 2, 4, 6, 8, 10], [9, 1]);

  // 7. Entrenamiento del modelo. Usamos `await` porque es un proceso que lleva tiempo.
  await model.fit(xs, ys, {
    epochs: EPOCHS,
    callbacks: {
      // Se ejecuta al finalizar cada iteración (época) para actualizar la barra y el texto
      onEpochEnd: (epoch, logs) => {
        const pct = (((epoch + 1) / EPOCHS) * 100).toFixed(1);
        progress.style.width = pct + "%";
        statusText.textContent = `Entrenando modelo... Época ${epoch + 1}/${EPOCHS} - Loss: ${logs.loss.toFixed(4)}`;
      },
    },
  });

  // 8. Entrenamiento terminado. Guardamos el modelo en la variable global.
  trainedModel = model;

  // 9. Actualizamos la interfaz para indicar que ya se puede usar
  statusText.textContent = `✓ Entrenamiento completado — modelo listo para usar`;
  trainBtn.textContent = "✓ Modelo entrenado";
  badge.className = "badge badge-done";
  badge.textContent = "Listo ✓";

  // Habilitamos el input y el botón de predicción
  document.getElementById("x-input").disabled = false;
  document.getElementById("predict-btn").disabled = false;
};

// Función para adivinar/predecir un valor basándose en lo que aprendió el modelo
const predict = () => {
  // Chequeo de seguridad: si el modelo aún no existe, no hacemos nada
  if (!trainedModel) return;

  // Leemos y validamos el número que ingresó el usuario
  const xVal = parseFloat(document.getElementById("x-input").value);
  if (isNaN(xVal)) {
    document.getElementById("result-value").textContent =
      "Ingresá un número válido";
    return;
  }

  // Ejecutamos la predicción:
  // Pasamos el valor dentro de un tensor 2D de [1 fila, 1 columna].
  // .dataSync() extrae el resultado del tensor de manera sincrónica.
  const result = trainedModel
    .predict(tf.tensor2d([xVal], [1, 1]))
    .dataSync()[0];

  // Mostramos el resultado en la pantalla redondeado a 4 decimales
  document.getElementById("result-value").textContent = result.toFixed(4);
  document.getElementById("result-hint").textContent =
    `y = f(${xVal}) ≈ ${result.toFixed(4)}`;
};

// Por último, registramos los "event listeners" (escuchadores de eventos)
// para que los botones ejecuten las funciones correspondientes al hacerles click.
document
  .getElementById("train-btn")
  .addEventListener("click", modeloSecuencial);
document.getElementById("predict-btn").addEventListener("click", predict);

// También permitimos que al apretar la tecla "Enter" en el input, se dispare la predicción.
document.getElementById("x-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") predict();
});
