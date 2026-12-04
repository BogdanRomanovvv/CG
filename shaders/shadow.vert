#version 450
layout(location = 0) in vec3 inPosition;
layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 view;
    mat4 proj;
    mat4 lightViewProj;
    vec4 cameraPosition;
    vec4 ambient;
    vec4 directionalDirection;
    vec4 directionalColor;
    uvec4 lightCounts;
    vec4 shadowParams;
} scene;
layout(set = 1, binding = 0) uniform ModelUBO {
    mat4 model;
    vec4 specularAndShininess;
    vec4 emission;
} material;
void main() {
    gl_Position = scene.lightViewProj * material.model * vec4(inPosition, 1.0);
}
