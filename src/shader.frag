#version 450

// layout(location = 0) specifies that this is the first (and only) output color
layout(location = 0) out vec4 outColor;

void main() {
    // Output a solid orange color (Red=1.0, Green=0.5, Blue=0.0, Alpha=1.0)
    outColor = vec4(1.0, 0.5, 0.0, 1.0);
}
