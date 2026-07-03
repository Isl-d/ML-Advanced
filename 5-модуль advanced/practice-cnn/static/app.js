// Variables for referencing the canvas and 2dcanvas context
var canvas, ctx;

// Track mouse state and the previous point so we can draw continuous strokes.
var mouseDown = 0;
var lastX = null, lastY = null;

// The visible canvas is drawn at high resolution for smooth strokes, then
// downscaled to 28x28 (the model's input size) only at prediction time.
var BRUSH = 18; // stroke width in canvas pixels (~EMNIST thickness after downscale)

// Map a mouse event to canvas-internal coordinates, accounting for CSS scaling.
function getMousePos(e) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  return {
    x: (e.clientX - rect.left) * scaleX,
    y: (e.clientY - rect.top) * scaleY,
  };
}

// Draw a thick, smooth stroke segment from the previous point to (x, y).
function drawTo(x, y) {
  ctx.strokeStyle = 'rgba(0,0,0,1)';
  ctx.fillStyle = 'rgba(0,0,0,1)';
  ctx.lineWidth = BRUSH;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  if (lastX !== null) {
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(x, y);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.arc(x, y, BRUSH / 2, 0, Math.PI * 2);
  ctx.fill();

  lastX = x;
  lastY = y;
}

function sketchpad_mouseDown(e) {
  mouseDown = 1;
  const p = getMousePos(e);
  lastX = null; // start a fresh stroke
  drawTo(p.x, p.y);
}

function sketchpad_mouseUp() {
  mouseDown = 0;
  lastX = null;
  lastY = null;
}

function sketchpad_mouseMove(e) {
  if (mouseDown === 1) {
    const p = getMousePos(e);
    drawTo(p.x, p.y);
  }
}

function clearCanvas() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

function reset() {
  clearCanvas();
  lastX = null;
  lastY = null;
  document.getElementById("prediction").innerHTML = "";
}

// Set-up the canvas and add our event handlers after the page has loaded
function init() {
  canvas = document.getElementById('sketchpad');
  if (canvas.getContext) {
    ctx = canvas.getContext('2d');
  }
  if (ctx) {
    canvas.addEventListener('mousedown', sketchpad_mouseDown, false);
    canvas.addEventListener('mousemove', sketchpad_mouseMove, false);
    window.addEventListener('mouseup', sketchpad_mouseUp, false);
  }
}

function predictData() {
  // Downscale the high-res drawing to 28x28 with smoothing (anti-aliased,
  // like EMNIST), then send the alpha channel as the pixel intensities.
  const tmp = document.createElement('canvas');
  tmp.width = 28;
  tmp.height = 28;
  const tctx = tmp.getContext('2d');
  tctx.imageSmoothingEnabled = true;
  tctx.drawImage(canvas, 0, 0, 28, 28);

  const data = tctx.getImageData(0, 0, 28, 28);
  var img = [];
  for (let i = 0; i < 28 * 28; i++) {
    img.push(data.data[4 * i + 3]); // alpha channel = stroke intensity
  }

  $.ajax({
    url: "/api/predict",
    type: "POST",
    headers: { "Accept": "application/json" },
    data: JSON.stringify(img),
    processData: false,
    success: (res, status) => {
      console.log(res);
      document.getElementById("prediction").innerHTML = res.prediction;
    }
  });
}
