// Rigid, metre-scale G1 links. Keep all static geometry on the GPU across frames.
function createScene(canvas, meshes) {
  "use strict";
  const gl = canvas.getContext("webgl2", {alpha: false, antialias: true});
  if (!gl) throw new Error("WebGL 2 unavailable");

  function program(vertex, fragment) {
    const id = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, "#version 300 es\nprecision highp float;\n" + src);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(id, shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(id);
    if (!gl.getProgramParameter(id, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(id));
    const result = {id};
    for (let i = 0; i < gl.getProgramParameter(id, gl.ACTIVE_UNIFORMS); i++) {
      const {name} = gl.getActiveUniform(id, i);
      result[name] = gl.getUniformLocation(id, name);
    }
    return result;
  }

  const ground = program(`
    uniform mat3 rays;
    out vec3 ray;
    void main() {
      vec2 p = vec2(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1.);
      ray = rays * vec3(p, 1.);
      gl_Position = vec4(p, 0., 1.);
    }`, `
    in vec3 ray;
    uniform vec3 eye;
    uniform float floorZ;
    out vec4 color;
    float grid(vec2 xy) {
      vec2 width = max(fwidth(xy), vec2(.00001));
      vec2 line = (1. - smoothstep(vec2(.1), vec2(1.), abs(fract(xy + .5) - .5) / width))
                  * (1. - smoothstep(vec2(.15), vec2(.5), width));
      return max(line.x, line.y);
    }
    void main() {
      float t = max(eye.z - floorZ, 0.) / max(-ray.z, .0001);
      vec2 xy = eye.xy + t * ray.xy;
      float lines = .40 * grid(xy * 4.) + .52 * grid(xy);
      float down = -normalize(ray).z;
      vec3 sky = mix(vec3(.953,.966,.981), vec3(.902,.933,.961), smoothstep(-.14,.36,-down));
      vec3 tile = vec3(.941,.954,.966) + .034 * down - vec3(.16,.135,.11) * lines;
      color = vec4(mix(sky, tile, smoothstep(.01,.22,down) * exp(-.002*t*t)), 1.);
    }`);

  // Project each link's bounding ellipsoid onto the floor. The footprint
  // broadens and fades with clearance, keeping the planted foot darkest.
  const quad = `vec2 corner() { return vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2. - 1.; }`;
  const shadow = program(quad + `
    uniform mat4 vp, model;
    uniform vec3 center, radii;
    uniform float floorZ;
    out vec2 uv;
    out float opacity;
    void main() {
      vec3 c = (model * vec4(center, 1.)).xyz;
      mat3 axes = transpose(mat3(model));
      vec3 z = axes[2] * radii;
      vec3 x = axes[0] * radii - .45 * z, y = axes[1] * radii + .30 * z;
      float h = max(0., c.z - floorZ);
      float blur = .024 + .27 * max(0., h - length(z));
      float xx = dot(x,x), xy = dot(x,y), yy = dot(y,y);
      float area = sqrt(max(0., xx*yy - xy*xy));
      // Cholesky factor of the projected covariance plus isotropic blur.
      float a = sqrt(xx + blur*blur), b = xy / a, d = sqrt(max(0., yy + blur*blur - b*b));
      opacity = .44 * area / (a*d + .0001);
      uv = corner() * 2.4;
      vec2 p = c.xy + vec2(-.45,.30) * h + mat2(a,b,0.,d) * uv;
      gl_Position = vp * vec4(p, floorZ, 1.);
    }`, `
    in vec2 uv;
    in float opacity;
    out vec4 color;
    void main() { color = vec4(.10,.17,.24, opacity * exp(-dot(uv,uv))); }`);

  // Instanced segments give the trail a consistent width even on ANGLE,
  // where gl.lineWidth is commonly restricted to one physical pixel.
  const trail = program(`
    layout(location=0) in vec3 startPoint;
    layout(location=1) in vec3 endPoint;
    layout(location=2) in vec2 q;
    uniform mat4 vp;
    uniform vec2 pixels;
    uniform float radius;
    out float side;
    void main() {
      vec4 a = vp * vec4(startPoint,1.), b = vp * vec4(endPoint,1.);
      vec2 dir = (b.xy * a.w - a.xy * b.w) * pixels;
      dir /= max(length(dir), .000001);
      vec4 p = q.x < 0. ? a : b;
      p.xy += (q.x * dir * .5 + q.y * vec2(-dir.y,dir.x)) * radius * 2. * p.w / pixels;
      side = q.y;
      gl_Position = p;
    }`, `
    in float side;
    out vec4 color;
    void main() { color = vec4(.025,.55,.51, 1. - smoothstep(.58,1.,abs(side))); }`);

  const shell = program(`
    layout(location=0) in vec3 position;
    layout(location=1) in vec3 normal;
    uniform mat4 vp, model;
    out vec3 world, n;
    void main() {
      world = (model * vec4(position, 1.)).xyz;
      n = normalize(mat3(model) * normal);
      gl_Position = vp * vec4(world, 1.);
    }`, `
    in vec3 world, n;
    uniform vec3 eye;
    uniform bool dark;
    out vec4 color;
    void main() {
      vec3 N = normalize(n), V = normalize(eye - world);
      vec3 L = normalize(vec3(.45,-.30,1.)), H = normalize(L + V);
      float sky = .5 + .5 * N.z;
      float key = max(dot(N,L),0.), facing = max(dot(N,V),0.);
      float rim = pow(1. - facing, 3.);
      float gloss = pow(max(dot(N,H),0.), dark ? 90. : 38.);
      float reflection = smoothstep(.24, .64, reflect(-V,N).z);
      vec3 base = dark ? vec3(.146,.175,.202) : vec3(.924,.939,.954);
      vec3 fill = mix(vec3(.46,.51,.57), vec3(.78,.82,.87), sky);
      vec3 rgb = base * (fill + .26 * key + .12 * facing);
      rgb += vec3(1.,.98,.94) * gloss * (dark ? .48 : .24);
      rgb += vec3(.72,.85,1.) * reflection * (dark ? .105 : .04);
      rgb += rim * (dark ? vec3(.28,.35,.42) : vec3(-.13,-.11,-.08));
      color = vec4(rgb,1.);
    }`);

  function attribute(slot, stride, offset, divisor = 0) {
    gl.enableVertexAttribArray(slot);
    gl.vertexAttribPointer(slot, 3, gl.FLOAT, false, stride * 4, offset * 4);
    gl.vertexAttribDivisor(slot, divisor);
  }

  function prepare({points, indices, dark}) {
    // Reuse the STL position indices, splitting normals at sharp creases.
    const heads = new Int32Array(points.length / 3).fill(-1);
    const next = new Int32Array(indices.length), elements = new Uint32Array(indices.length);
    const vertices = new Float32Array(indices.length * 6);
    let count = 0;
    for (let i = 0; i < indices.length; i += 3) {
      const a = 3 * indices[i], b = 3 * indices[i+1], c = 3 * indices[i+2];
      const x = points[b]-points[a], y = points[b+1]-points[a+1], z = points[b+2]-points[a+2];
      const u = points[c]-points[a], v = points[c+1]-points[a+1], w = points[c+2]-points[a+2];
      let nx = y*w-z*v, ny = z*u-x*w, nz = x*v-y*u;
      const len = Math.sqrt(nx*nx + ny*ny + nz*nz) || 1;
      nx /= len; ny /= len; nz /= len;
      for (let j = i; j < i+3; j++) {
        const index = indices[j];
        let k = heads[index];
        for (; k !== -1; k = next[k]) {
          const p = vertices[6*k+3], q = vertices[6*k+4], r = vertices[6*k+5];
          if (nx*p + ny*q + nz*r >= .80 * Math.sqrt(p*p + q*q + r*r)) break;
        }
        if (k === -1) {
          k = count++;
          next[k] = heads[index];
          heads[index] = k;
          for (let d = 0; d < 3; d++) vertices[6*k+d] = points[3*index+d];
        }
        elements[j] = k;
        vertices[6*k+3] += nx; vertices[6*k+4] += ny; vertices[6*k+5] += nz;
      }
    }
    const center = [], radii = [];
    for (let d = 0; d < 3; d++) {
      let lo = Infinity, hi = -Infinity;
      for (let i = d; i < points.length; i += 3) {
        lo = Math.min(lo, points[i]);
        hi = Math.max(hi, points[i]);
      }
      center.push((lo + hi) / 2);
      radii.push((hi - lo) / 2);
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, vertices.subarray(0, 6*count), gl.STATIC_DRAW);
    attribute(0, 6, 0);
    attribute(1, 6, 3);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, elements, gl.STATIC_DRAW);
    return {vao, center, radii, dark, count: elements.length};
  }

  const parts = meshes.map(prepare);
  const pathVAO = gl.createVertexArray(), pathBuffer = gl.createBuffer();
  gl.bindVertexArray(pathVAO);
  gl.bindBuffer(gl.ARRAY_BUFFER, pathBuffer);
  attribute(0, 3, 0, 1);
  attribute(1, 3, 3, 1);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(2);
  gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

  return function draw({models, eye, target, path, floorZ = 0}) {
    const {width, height} = canvas;
    if (!width || !height) return;
    gl.viewport(0, 0, width, height);
    const delta = [0,1,2].map(i => target[i] - eye[i]);
    const distance = Math.hypot(...delta);
    const f = delta.map(x => x / distance);
    const h = Math.hypot(f[0], f[1]);
    const right = h ? [f[1]/h, -f[0]/h, 0] : [1,0,0];
    const up = [right[1]*f[2], -right[0]*f[2], h];
    const sy = Math.tan(Math.PI / 9), sx = sy * width / height;
    const near = .02, far = 500, k = (far+near)/(far-near);
    const vp = new Float32Array(16), rays = new Float32Array(9);
    for (let i = 0; i < 3; i++) {
      rays[i] = right[i]*sx; rays[i+3] = up[i]*sy; rays[i+6] = f[i];
      vp[4*i] = right[i]/sx; vp[4*i+1] = up[i]/sy;
      vp[4*i+2] = f[i]*k; vp[4*i+3] = f[i];
      for (let j = 0; j < 4; j++) vp[12+j] -= vp[4*i+j] * eye[i];
    }
    vp[14] -= 2*near*far/(far-near);
    gl.bindVertexArray(null);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(ground.id);
    gl.uniformMatrix3fv(ground.rays, false, rays);
    gl.uniform3fv(ground.eye, eye);
    gl.uniform1f(ground.floorZ, floorZ);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.enable(gl.BLEND);
    gl.useProgram(shadow.id);
    gl.uniformMatrix4fv(shadow.vp, false, vp);
    gl.uniform1f(shadow.floorZ, floorZ);
    parts.forEach((part, i) => {
      gl.uniformMatrix4fv(shadow.model, false, models[i]);
      gl.uniform3fv(shadow.center, part.center);
      gl.uniform3fv(shadow.radii, part.radii);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    });

    if (path.length >= 6) {
      gl.useProgram(trail.id);
      gl.uniformMatrix4fv(trail.vp, false, vp);
      gl.uniform2f(trail.pixels, width, height);
      gl.uniform1f(trail.radius, 2 * width / (canvas.clientWidth || width));
      gl.bindVertexArray(pathVAO);
      gl.bindBuffer(gl.ARRAY_BUFFER, pathBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, path, gl.DYNAMIC_DRAW);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, path.length / 3 - 1);
    }

    gl.disable(gl.BLEND);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.useProgram(shell.id);
    gl.uniformMatrix4fv(shell.vp, false, vp);
    gl.uniform3fv(shell.eye, eye);
    parts.forEach((part, i) => {
      gl.bindVertexArray(part.vao);
      gl.uniformMatrix4fv(shell.model, false, models[i]);
      gl.uniform1i(shell.dark, part.dark ? 1 : 0);
      gl.drawElements(gl.TRIANGLES, part.count, gl.UNSIGNED_INT, 0);
    });
  };
}
