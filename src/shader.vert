#version 450

layout(location = 0) in vec2 inPosition;
layout(location = 1) in vec3 inColor;
layout(location = 2) in vec2 inTexCoord;

layout(location = 0) out vec3 fragColor;
layout(location = 1) out vec2 fragTexCoord;
// This defines our Uniform Buffer Object.
// We'll bind our buffer to set 0, binding 0.
layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 mvp; // Model-View-Projection matrix
} ubo;

void main() {
    // We transform the input position by the matrix from the UBO.
    gl_Position = ubo.mvp * vec4(inPosition, 0.0, 1.0);
    fragColor = inColor;
    fragTexCoord = inTexCoord;
}
