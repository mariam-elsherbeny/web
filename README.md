# Doodle Duel

**A tiny drawing game where you race the clock and challenge an AI to guess your doodles.**

<p align="center">
  <a href="https://mariam-elsherbeny.github.io/web/"><strong>PLAY DOODLE DUEL ↗</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/HTML5-E34F26?logo=html5&logoColor=white" />
  <img src="https://img.shields.io/badge/CSS3-1572B6?logo=css3&logoColor=white" />
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black" />
  <img src="https://img.shields.io/badge/CNN-On--device%20inference-8A63D2" />
  <img src="https://img.shields.io/badge/Hosting-GitHub%20Pages-222222?logo=github&logoColor=white" />
</p>

## The game

You get **three words a day**, with **20 seconds** to draw each one. The AI looks at your sketch and tries to identify it before time runs out. Score points for fooling the model less, build a daily streak, and see how your doodles stack up.

Everyone gets the same three daily prompts. Want more rounds? Practice mode gives you another set.

## How it works

1. Draw on the canvas using touch or a pointer.
2. The drawing is cropped, resized, centred, and converted to a 28×28 grayscale input.
3. A compact CNN runs directly in the browser and predicts one of 10 classes.
4. The prediction is shown with its top confidence scores. If confidence is below the configured threshold, the model can reject the drawing instead of making a guess.
5. Correct guesses earn points based on the time remaining.

The browser-side CNN is implemented in JavaScript. Its exported weights are bundled with the app, so inference does not require a separate backend or an API request.

## Features

- Daily three-prompt challenge with the same seeded prompts for everyone.
- Practice mode for extra rounds.
- 20-second drawing timer and live AI guesses.
- Confidence threshold for uncertain predictions.
- Points, daily streaks, and saved daily results in browser storage.
- Shareable result cards and challenge links to compare scores with friends.
- Sound controls, touch-friendly drawing, and responsive layout.

## Model

The game currently recognises 10 classes: cat, house, tree, fish, car, star, apple, bicycle, clock, and flower.

The in-browser CNN uses two convolution + ReLU + max-pooling blocks (32 and 64 channels), followed by dense layers and softmax. The drawing is preprocessed to match the model's 28×28 input format. A confidence threshold determines whether the model returns its top class or declines to guess.

## Run it

This is a static browser app. Open `index.html` in a modern browser, or serve the repository root with any local static web server. No backend is required for gameplay.

## Author

**Mariam Elsherbeny** · [GitHub](https://github.com/mariam-elsherbeny) · [LinkedIn](https://www.linkedin.com/in/mariam-el-sherbeny/)
