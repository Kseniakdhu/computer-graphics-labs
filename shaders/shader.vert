#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;

layout(location = 0) out vec3 fragWorldPosition;
layout(location = 1) out vec3 fragWorldNormal;

layout(set = 0, binding = 0, std140) uniform Scene {
    mat4 model;
    mat4 view;
    mat4 projection;
    vec4 cameraPosition;
    vec4 lightDirection;
    vec4 lightColorIntensity;
    vec4 ambientColorIntensity;
    vec4 albedo;
    vec4 specularColorShininess;
} scene;

void main() {
    vec4 worldPosition = scene.model * vec4(inPosition, 1.0);
    fragWorldPosition = worldPosition.xyz;
    fragWorldNormal = normalize(mat3(transpose(inverse(scene.model))) * inNormal);
    gl_Position = scene.projection * scene.view * worldPosition;
}
