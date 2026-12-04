#version 450

// Форматы структур должны совпадать с PointLightGPU и SpotLightGPU в C++.
struct PointLight {
    vec4 position;
    vec4 colorIntensity;
};
struct SpotLight {
    vec4 position;
    vec4 direction;
    vec4 colorIntensity;
    vec4 coneAngles;
};

// Общий uniform-буфер сцены; значения приходят из набора set 0, binding 0.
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
layout(set = 0, binding = 3) uniform sampler2DShadow shadowMap;
// Runtime-массивы в storage buffers: размер задаётся CPU, фиксированного лимита в GLSL нет.
layout(set = 0, binding = 1, std430) readonly buffer PointLightBuffer { PointLight pointLights[]; } points;
layout(set = 0, binding = 2, std430) readonly buffer SpotLightBuffer { SpotLight spotLights[]; } spots;
// Материал текущей модели — отдельный набор set 1.
layout(set = 1, binding = 0) uniform ModelUBO {
    mat4 model;
    vec4 specularAndShininess;
    vec4 emission;
} material;
layout(set = 1, binding = 1) uniform sampler2D albedoTexture;

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec2 texCoord;
layout(location = 0) out vec4 outColor;

// Считает диффузную и зеркальную составляющие для одного направления света.
// N — нормаль поверхности, V — направление к камере, L — направление к свету.
vec3 evaluateBlinnPhong(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 baseColor) {
    // Диффузная часть использует N·L, а блик — half-вектор между взглядом и светом.
    float nDotL = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float specular = nDotL > 0.0
        ? pow(max(dot(N, H), 0.0), max(material.specularAndShininess.w, 1.0))
        : 0.0;
    // Shininess задаёт степень: чем она выше, тем уже и резче блик.
    return (baseColor * nDotL + material.specularAndShininess.rgb * specular) * radiance;
}

void main() {
    if (material.emission.a > 0.5) {
        // Для маркеров и линий сразу выводим постоянный emission-цвет.
        outColor = vec4(material.emission.rgb, 1.0);
        return;
    }
    vec3 N = normalize(worldNormal);
    // Направление от текущего фрагмента к наблюдателю.
    vec3 V = normalize(scene.cameraPosition.xyz - worldPosition);
    // Базовое задание: одна альбедо-текстура без дополнительных эффектов.
    vec3 baseColor = texture(albedoTexture, texCoord).rgb;
    // Ambient не зависит от ориентации поверхности и добавляется один раз.
    vec3 result = baseColor * scene.ambient.rgb * scene.ambient.a;

    // Направленный свет одинаково освещает все точки сцены, затухания по расстоянию нет.
    vec3 dirL = normalize(-scene.directionalDirection.xyz);
    vec4 lightClip = scene.lightViewProj * vec4(worldPosition, 1.0);
    vec3 shadowCoord = lightClip.xyz / lightClip.w;
    shadowCoord.xy = shadowCoord.xy * 0.5 + 0.5;
    float visibility = 1.0;
    if (all(greaterThanEqual(shadowCoord.xy, vec2(0.0))) && all(lessThanEqual(shadowCoord.xy, vec2(1.0))) &&
        shadowCoord.z >= 0.0 && shadowCoord.z <= 1.0) {
        visibility = texture(shadowMap, vec3(shadowCoord.xy, shadowCoord.z - scene.shadowParams.x));
    }
    result += evaluateBlinnPhong(N, V, dirL, scene.directionalColor.rgb * scene.directionalColor.a * visibility, baseColor);

    // Каждый точечный источник освещает поверхность из своей позиции во все стороны.
    for (uint i = 0; i < scene.lightCounts.x; ++i) {
        PointLight light = points.pointLights[i];
        vec3 delta = light.position.xyz - worldPosition;
        float distanceSquared = max(dot(delta, delta), 0.0001);
        // Точечный свет ослабевает обратно пропорционально квадрату расстояния.
        result += evaluateBlinnPhong(N, V, normalize(delta),
            light.colorIntensity.rgb * light.colorIntensity.a / distanceSquared, baseColor);
    }

    // Прожектор использует такое же затухание, дополнительно ограничивая вклад конусом.
    for (uint i = 0; i < scene.lightCounts.y; ++i) {
        SpotLight light = spots.spotLights[i];
        vec3 delta = light.position.xyz - worldPosition;
        float distanceSquared = max(dot(delta, delta), 0.0001);
        vec3 fromLight = -normalize(delta);
        float theta = dot(fromLight, normalize(light.direction.xyz));
        // Плавно переходим от полного света внутри внутреннего угла к нулю снаружи.
        float cone = smoothstep(light.coneAngles.y, light.coneAngles.x, theta);
        result += evaluateBlinnPhong(N, V, normalize(delta),
            light.colorIntensity.rgb * light.colorIntensity.a * cone / distanceSquared, baseColor);
    }

    // Записываем суммарный цвет ambient, направленного, точечного и прожекторного света.
    outColor = vec4(result, 1.0);
}
