// Variables for referencing the canvas and 2dcanvas context
var canvas, ctx;

// Variables to keep track of the mouse position and left-button status
var mouseX, mouseY, mouseDown = 0;

// Last drawn position, so strokes are continuous lines instead of stray dots
var lastX, lastY;

// Draws a dot at a specific position on the supplied canvas name
// Parameters are: A canvas context, the x position, the y position
function drawDot(ctx, x, y) {
  ctx.beginPath();
  ctx.arc(x, y, ctx.lineWidth / 2, 0, 2 * Math.PI);
  ctx.fill();
}

// Draws a continuous line segment from the previous point to the current one
function drawLine(ctx, x0, y0, x1, y1) {
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();
}

// Clear the canvas context using the canvas width and height
function clearCanvas(canvas, ctx) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

// Keep track of the mouse button being pressed and draw a dot at current location
function sketchpad_mouseDown() {
  mouseDown = 1;
  lastX = mouseX / 5;
  lastY = mouseY / 5;
  drawDot(ctx, lastX, lastY);
}

// Keep track of the mouse button being released
function sketchpad_mouseUp() {
  mouseDown = 0;
}

// Keep track of the mouse position and draw a line if mouse button is currently pressed
function sketchpad_mouseMove(e) {
  // Update the mouse co-ordinates when moved
  getMousePos(e);

  // Draw a continuous line if the mouse button is currently being pressed
  if (mouseDown == 1) {
    const x = mouseX / 5;
    const y = mouseY / 5;
    drawLine(ctx, lastX, lastY, x, y);
    lastX = x;
    lastY = y;
  }
}

function reset() {
  clearCanvas(canvas, ctx);
}

// Get the current mouse position relative to the top-left of the canvas
function getMousePos(e) {
  if (!e)
    var e = event;

  if (e.offsetX) {
    mouseX = e.offsetX;
    mouseY = e.offsetY;
  } else if (e.layerX) {
    mouseX = e.layerX;
    mouseY = e.layerY;
  }
}

// Set-up the canvas and add our event handlers after the page has loaded
function init() {
  // Get the specific canvas element from the HTML document
  canvas = document.getElementById('sketchpad');

  // If the browser supports the canvas tag, get the 2d drawing context for this canvas
  if (canvas.getContext) {
    ctx = canvas.getContext('2d');
    ctx.mozImageSmoothingEnabled = false;
    ctx.webkitImageSmoothingEnabled = false;
    ctx.msImageSmoothingEnabled = false;
    ctx.imageSmoothingEnabled = false;

    // Brush settings: a soft, rounded ~2px stroke that mimics EMNIST strokes
    ctx.strokeStyle = 'black';
    ctx.fillStyle = 'black';
    ctx.lineWidth = 2;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
  }

  // Check that we have a valid context to draw on/with before adding event handlers
  if (ctx) {
    canvas.addEventListener('mousedown', sketchpad_mouseDown, false);
    canvas.addEventListener('mousemove', sketchpad_mouseMove, false);
    window.addEventListener('mouseup', sketchpad_mouseUp, false);
  }
}

function predictData() {
  // const normalarray = Array.prototype.slice.call(imgdata);
  const data = ctx.getImageData(0,0,28,28);
  // The raw EMNIST images the model was trained on are stored transposed
  // relative to a normal upright drawing, so send the canvas column-major
  // (i.e. transposed) to match the training orientation. We read the alpha
  // channel as the stroke intensity.
  var img = []
  for(let c = 0; c < 28; c++) {
    for(let r = 0; r < 28; r++) {
      img.push(data.data[4 * (r * 28 + c) + 3]);
    }
  }
  $.ajax({
    url: "/api/predict",
    type: "POST",
    headers: {
      "Accept": "application/json"
    },
    data: JSON.stringify(img),
    processData: false,
    success: (res, status) => {
      console.log(res);
      document.getElementById("prediction").innerHTML = res.prediction;
    }
  });
}
