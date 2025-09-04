#version 450

layout(location = 0) in vec2 inPosition;

// This defines our Uniform Buffer Object.
// We'll bind our buffer to set 0, binding 0.
layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 mvp; // Model-View-Projection matrix
} ubo;

void main() {
    // We transform the input position by the matrix from the UBO.
    gl_Position = ubo.mvp * vec4(inPosition, 0.0, 1.0);
}
