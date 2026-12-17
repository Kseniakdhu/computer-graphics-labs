#version 450

layout(location = 0) in vec3 fragWorldPosition;
layout(location = 1) in vec3 fragWorldNormal;
layout(location = 2) in vec2 fragUV;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0, std140) uniform Scene {
    mat4 model;
    mat4 view;
    mat4 projection;
    vec4 cameraPosition;
    vec4 lightDirection;
    vec4 lightColorIntensity;
    vec4 ambientColorIntensity;
    vec4 albedo;
    vec4 atlasRegion;
    vec4 uvRepeat;
    vec4 specularColorShininess;
    vec4 textureOptions;
} scene;

layout(set = 0, binding = 1) uniform sampler2D albedoTexture;

void main() {
    vec2 tiledUV = fract(fragUV * scene.uvRepeat.xy);
    vec2 atlasUV = scene.atlasRegion.xy + tiledUV * scene.atlasRegion.zw;
    vec3 albedo = scene.albedo.rgb;
    if (scene.textureOptions.x > 0.5) {
        albedo *= texture(albedoTexture, atlasUV).rgb;
    }
    vec3 N = normalize(fragWorldNormal);
    vec3 L = normalize(-scene.lightDirection.xyz);
    vec3 V = normalize(scene.cameraPosition.xyz - fragWorldPosition);
    vec3 H = normalize(L + V);

    float diffuseFactor = max(dot(N, L), 0.0);
    float specularFactor = diffuseFactor > 0.0
        ? pow(max(dot(N, H), 0.0), scene.specularColorShininess.w)
        : 0.0;

    vec3 ambient = scene.ambientColorIntensity.rgb
                 * scene.ambientColorIntensity.a * albedo;
    vec3 diffuse = scene.lightColorIntensity.rgb * scene.lightColorIntensity.a
                 * diffuseFactor * albedo;
    vec3 specular = scene.lightColorIntensity.rgb * scene.lightColorIntensity.a
                  * specularFactor * scene.specularColorShininess.rgb;

    vec3 linearColor = ambient + diffuse + specular;
    vec3 mapped = linearColor / (linearColor + vec3(1.0));
    outColor = vec4(pow(mapped, vec3(1.0 / 2.2)), 1.0);
}
