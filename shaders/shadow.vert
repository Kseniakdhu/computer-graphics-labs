#version 450

layout(location = 0) in vec3 inPosition;

layout(set = 0, binding = 0, std140) uniform Scene {
    mat4 model;
    mat4 view;
    mat4 projection;
    mat4 lightViewProjection;
} scene;

void main() {
    gl_Position = scene.lightViewProjection * scene.model * vec4(inPosition, 1.0);
}
