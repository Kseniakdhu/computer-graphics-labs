#include "application.hpp"

#include <imgui.h>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <array>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <vk_mem_alloc.h>
#include <glm/glm.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/ext/matrix_clip_space.hpp>

namespace application {

struct SceneUniform {
    glm::mat4 model;
    glm::mat4 view;
    glm::mat4 projection;
    glm::vec4 cameraPosition;
    glm::vec4 lightDirection;
    glm::vec4 lightColorIntensity;
    glm::vec4 ambientColorIntensity;
    glm::vec4 albedo;
    glm::vec4 specularColorShininess;
};

SceneUniform transforms{};

bool perspectiveProjection = true;
float cameraPosition[3] = {3.2f, 2.2f, 5.2f};
float cameraYaw = -121.6f;
float cameraPitch = -19.0f;
float cameraFov = 45.0f;
float cameraOrthoSize = 3.5f;

float lightDirection[3] = {-0.7f, -1.0f, -0.5f};
float lightColor[3] = {1.0f, 0.94f, 0.82f};
float lightIntensity = 1.8f;
float ambientColor[3] = {0.30f, 0.38f, 0.55f};
float ambientIntensity = 0.20f;
float albedo[3] = {0.96f, 0.42f, 0.67f};
float specularColor[3] = {1.0f, 0.95f, 0.88f};
float shininess = 48.0f;

VkBuffer uniformBuffer = VK_NULL_HANDLE;
VmaAllocation uniformAllocation = VK_NULL_HANDLE;
VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
VkPipeline graphicsPipeline = VK_NULL_HANDLE;
VkBuffer indexBuffer = VK_NULL_HANDLE;
VmaAllocation indexAllocation = VK_NULL_HANDLE;
VkBuffer vertexBuffer = VK_NULL_HANDLE;
VmaAllocation vertexAllocation = VK_NULL_HANDLE;

struct Vertex {
    glm::vec3 pos;
    glm::vec3 normal;
};

const std::array<glm::vec3, 8> corners = {{
    {-1.0f, -0.5f, -0.75f}, {1.0f, -0.5f, -0.75f},
    {1.0f, 0.5f, -0.75f}, {-1.0f, 0.5f, -0.75f},
    {-1.0f, -0.5f, 0.75f}, {1.0f, -0.5f, 0.75f},
    {1.0f, 0.5f, 0.75f}, {-1.0f, 0.5f, 0.75f}
}};

std::array<Vertex, 24> makeVertices() {
    constexpr uint32_t faces[6][4] = {
        {0, 3, 2, 1},
        {4, 5, 6, 7},
        {0, 4, 7, 3},
        {1, 2, 6, 5},
        {0, 1, 5, 4},
        {3, 7, 6, 2}
    };
    std::array<Vertex, 24> result{};
    for (size_t face = 0; face < 6; ++face) {
        const glm::vec3 p0 = corners[faces[face][0]];
        const glm::vec3 p1 = corners[faces[face][1]];
        const glm::vec3 p2 = corners[faces[face][2]];
        const glm::vec3 normal = glm::normalize(glm::cross(p1 - p0, p2 - p0));
        for (size_t i = 0; i < 4; ++i) {
            result[face * 4 + i] = {corners[faces[face][i]], normal};
        }
    }
    return result;
}

const std::array<Vertex, 24> vertices = makeVertices();

const std::array<uint16_t, 36> indices = [] {
    std::array<uint16_t, 36> result{};
    for (uint16_t f = 0; f < 6; ++f) {
        const uint16_t v = static_cast<uint16_t>(f * 4);
        const size_t i = static_cast<size_t>(f) * 6;
        result[i + 0] = v;
        result[i + 1] = v + 1;
        result[i + 2] = v + 2;
        result[i + 3] = v;
        result[i + 4] = v + 2;
        result[i + 5] = v + 3;
    }
    return result;
}();

std::vector<char> readFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open shader file: " + filename);
    }

    size_t fileSize = static_cast<size_t>(file.tellg());

    std::vector<char> buffer(fileSize);

    file.seekg(0);
    file.read(buffer.data(), fileSize);
    file.close();

    return buffer;
}

VkShaderModule createShaderModule(const std::vector<char>& code,VkDevice device) {

    VkShaderModuleCreateInfo shaderModuleCreateInfo{};

    shaderModuleCreateInfo.sType =VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shaderModuleCreateInfo.codeSize = code.size();
    shaderModuleCreateInfo.pCode =reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule shaderModule = VK_NULL_HANDLE;

    vkCreateShaderModule(device,&shaderModuleCreateInfo,nullptr,&shaderModule);

    return shaderModule;
}


void updateProjection(VkExtent2D extent) {
    if (extent.width == 0 || extent.height == 0) {
        throw std::runtime_error("Invalid swapchain extent");
    }

    const float aspect =float(extent.width) / float(extent.height);

    if (perspectiveProjection) {
        transforms.projection = glm::perspectiveRH_ZO(glm::radians(cameraFov), aspect, 0.1f, 100.0f);
    }
    else {
        transforms.projection = glm::orthoRH_ZO(-cameraOrthoSize * aspect,cameraOrthoSize * aspect,-cameraOrthoSize,cameraOrthoSize,0.1f,100.0f);
    }

    transforms.projection[1][1] *= -1.0f;
}

bool initialize() {
    auto& context = graphics::internal::context;
    const VkDevice device = context.device;
    VkShaderModule vertShaderModule = VK_NULL_HANDLE;
    VkShaderModule fragShaderModule = VK_NULL_HANDLE;

    try {
        const auto vertShaderCode = readFile("shaders/shader.vert.spv");
        const auto fragShaderCode = readFile("shaders/shader.frag.spv");
        vertShaderModule = createShaderModule(vertShaderCode, device);
        fragShaderModule = createShaderModule(fragShaderCode, device);

        VkPipelineShaderStageCreateInfo vertStage{};
        vertStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        vertStage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        vertStage.module = vertShaderModule;
        vertStage.pName = "main";

        VkPipelineShaderStageCreateInfo fragStage{};
        fragStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        fragStage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        fragStage.module = fragShaderModule;
        fragStage.pName = "main";

        VkPipelineShaderStageCreateInfo shaderStages[] = {vertStage, fragStage};

        VkVertexInputBindingDescription vertexBinding{};
        vertexBinding.binding = 0;
        vertexBinding.stride = sizeof(Vertex);
        vertexBinding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

        VkVertexInputAttributeDescription vertexAttributes[2]{};
        vertexAttributes[0].binding = 0;
        vertexAttributes[0].location = 0;
        vertexAttributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
        vertexAttributes[0].offset = offsetof(Vertex, pos);

        vertexAttributes[1].binding = 0;
        vertexAttributes[1].location = 1;
        vertexAttributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
        vertexAttributes[1].offset = offsetof(Vertex, normal);

        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vertexInput.vertexBindingDescriptionCount = 1;
        vertexInput.pVertexBindingDescriptions = &vertexBinding;
        vertexInput.vertexAttributeDescriptionCount = 2;
        vertexInput.pVertexAttributeDescriptions = vertexAttributes;
        VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
        inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        inputAssembly.primitiveRestartEnable = VK_FALSE;

        VkPipelineViewportStateCreateInfo viewportState{};
        viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewportState.viewportCount = 1;
        viewportState.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rasterization{};
        rasterization.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rasterization.depthClampEnable = VK_FALSE;
        rasterization.rasterizerDiscardEnable = VK_FALSE;
        rasterization.depthBiasEnable = VK_FALSE;
        rasterization.polygonMode = VK_POLYGON_MODE_FILL;
        rasterization.cullMode = VK_CULL_MODE_NONE;
        rasterization.frontFace = VK_FRONT_FACE_CLOCKWISE;
        rasterization.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo multisampling{};
        multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        multisampling.sampleShadingEnable = VK_FALSE;

        VkPipelineDepthStencilStateCreateInfo depthStencil{};
        depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        depthStencil.depthTestEnable = VK_TRUE;
        depthStencil.depthWriteEnable = VK_TRUE;
        depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;
        depthStencil.depthBoundsTestEnable = VK_FALSE;
        depthStencil.stencilTestEnable = VK_FALSE;

        VkPipelineColorBlendAttachmentState colorAttachment{};
        colorAttachment.blendEnable = VK_FALSE;
        colorAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |VK_COLOR_COMPONENT_G_BIT |VK_COLOR_COMPONENT_B_BIT |VK_COLOR_COMPONENT_A_BIT;

        VkPipelineColorBlendStateCreateInfo colorBlending{};
        colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        colorBlending.attachmentCount = 1;
        colorBlending.pAttachments = &colorAttachment;

        VkDynamicState dynamicStates[] = {VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR};

        VkPipelineDynamicStateCreateInfo dynamicState{};
        dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamicState.dynamicStateCount = 2;
        dynamicState.pDynamicStates = dynamicStates;
        VkDescriptorSetLayoutBinding matrixBinding{};
        matrixBinding.binding = 0;
        matrixBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        matrixBinding.descriptorCount = 1;
        matrixBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = 1;
        layoutInfo.pBindings = &matrixBinding;

        if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr,
                        &descriptorSetLayout) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create descriptor set layout");
        }

        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout;

        if (vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr,
                                   &pipelineLayout) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create pipeline layout");
        }

        VkGraphicsPipelineCreateInfo graphicsPipelineCreateInfo{};
        graphicsPipelineCreateInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        graphicsPipelineCreateInfo.stageCount = 2;
        graphicsPipelineCreateInfo.pStages = shaderStages;
        graphicsPipelineCreateInfo.pVertexInputState = &vertexInput;
        graphicsPipelineCreateInfo.pInputAssemblyState = &inputAssembly;
        graphicsPipelineCreateInfo.pViewportState = &viewportState;
        graphicsPipelineCreateInfo.pRasterizationState = &rasterization;
        graphicsPipelineCreateInfo.pMultisampleState = &multisampling;
        graphicsPipelineCreateInfo.pDepthStencilState = &depthStencil;
        graphicsPipelineCreateInfo.pColorBlendState = &colorBlending;
        graphicsPipelineCreateInfo.pDynamicState = &dynamicState;
        graphicsPipelineCreateInfo.layout = pipelineLayout;
        graphicsPipelineCreateInfo.renderPass = context.render_pass;
        graphicsPipelineCreateInfo.subpass = 0;

        if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1,
                                      &graphicsPipelineCreateInfo, nullptr,
                                      &graphicsPipeline) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create graphics pipeline");
        }

        vkDestroyShaderModule(device, vertShaderModule, nullptr);
        vkDestroyShaderModule(device, fragShaderModule, nullptr);
        vertShaderModule = VK_NULL_HANDLE;
        fragShaderModule = VK_NULL_HANDLE;

        VkBufferCreateInfo vertexBufferInfo{};
        vertexBufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        vertexBufferInfo.size = sizeof(vertices);
        vertexBufferInfo.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        vertexBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo vertexAllocationInfo{};
        vertexAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
        vertexAllocationInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;

        if (vmaCreateBuffer(context.allocator, &vertexBufferInfo, &vertexAllocationInfo,
                            &vertexBuffer, &vertexAllocation, nullptr) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create vertex buffer");
        }
        if (vmaCopyMemoryToAllocation(context.allocator, vertices.data(), vertexAllocation,
                                      0, sizeof(vertices)) != VK_SUCCESS) {
            throw std::runtime_error("Failed to upload vertices");
        }

        VkBufferCreateInfo indexBufferInfo{};
        indexBufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        indexBufferInfo.size = sizeof(indices);
        indexBufferInfo.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
        indexBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo indexAllocationInfo{};
        indexAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
        indexAllocationInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;

        if (vmaCreateBuffer(context.allocator, &indexBufferInfo, &indexAllocationInfo,
                            &indexBuffer, &indexAllocation, nullptr) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create index buffer");
        }

        if (vmaCopyMemoryToAllocation(context.allocator, indices.data(), indexAllocation,
                                      0, sizeof(indices)) != VK_SUCCESS) {
            throw std::runtime_error("Failed to upload indices");
        }

        transforms.model = glm::mat4(1.0f);
        transforms.view = glm::mat4(1.0f);
        updateProjection(context.swapchain_extent);

        VkBufferCreateInfo uniformBufferInfo{};
        uniformBufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        uniformBufferInfo.size = sizeof(SceneUniform);
        uniformBufferInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        uniformBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo uniformAllocationInfo{};
        uniformAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
        uniformAllocationInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;

        if (vmaCreateBuffer(context.allocator, &uniformBufferInfo, &uniformAllocationInfo,
                            &uniformBuffer, &uniformAllocation, nullptr) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create uniform buffer");
        }

        if (vmaCopyMemoryToAllocation(context.allocator, &transforms, uniformAllocation,
                                      0, sizeof(transforms)) != VK_SUCCESS) {
            throw std::runtime_error("Failed to upload matrices");
        }

        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        poolSize.descriptorCount = 1;

        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = 1;
        poolInfo.pPoolSizes = &poolSize;

        if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create descriptor pool");
        }

        VkDescriptorSetAllocateInfo setInfo{};
        setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        setInfo.descriptorPool = descriptorPool;
        setInfo.descriptorSetCount = 1;
        setInfo.pSetLayouts = &descriptorSetLayout;

        if (vkAllocateDescriptorSets(device, &setInfo, &descriptorSet) != VK_SUCCESS) {
            throw std::runtime_error("Failed to allocate descriptor set");
        }

        VkDescriptorBufferInfo bufferInfo{};
        bufferInfo.buffer = uniformBuffer;
        bufferInfo.offset = 0;
        bufferInfo.range = sizeof(SceneUniform);

        VkWriteDescriptorSet descriptorWrite{};
        descriptorWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        descriptorWrite.dstSet = descriptorSet;
        descriptorWrite.dstBinding = 0;
        descriptorWrite.descriptorCount = 1;
        descriptorWrite.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        descriptorWrite.pBufferInfo = &bufferInfo;

        vkUpdateDescriptorSets(device, 1, &descriptorWrite, 0, nullptr);
        return true;
    } catch (const std::exception& error) {
        vkDestroyShaderModule(device, vertShaderModule, nullptr);
        vkDestroyShaderModule(device, fragShaderModule, nullptr);
        shutdown();
        std::cerr << error.what() << std::endl;
        return false;
    }
}

void shutdown() {
    auto& context = graphics::internal::context;
    if (context.device == VK_NULL_HANDLE) {
        return;
    }
    vkDeviceWaitIdle(context.device);

    vkDestroyPipeline(context.device, graphicsPipeline, nullptr);
    vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
    vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
    vkDestroyDescriptorSetLayout(context.device, descriptorSetLayout, nullptr);

    if (uniformBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, uniformBuffer, uniformAllocation);
    }
    if (indexBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, indexBuffer, indexAllocation);
    }
    if (vertexBuffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, vertexBuffer, vertexAllocation);
    }

    graphicsPipeline = VK_NULL_HANDLE;
    descriptorPool = VK_NULL_HANDLE;
    descriptorSet = VK_NULL_HANDLE;
    pipelineLayout = VK_NULL_HANDLE;
    descriptorSetLayout = VK_NULL_HANDLE;
    uniformBuffer = VK_NULL_HANDLE;
    uniformAllocation = VK_NULL_HANDLE;
    indexBuffer = VK_NULL_HANDLE;
    indexAllocation = VK_NULL_HANDLE;
    vertexBuffer = VK_NULL_HANDLE;
    vertexAllocation = VK_NULL_HANDLE;
}

void update([[maybe_unused]] double time) {
    ImGui::SetNextWindowSize(ImVec2(425, 490), ImGuiCond_FirstUseEver);
    ImGui::Begin("Lab 2 - Camera and Lighting");
    if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Perspective projection", &perspectiveProjection);
        ImGui::DragFloat3("Camera position", cameraPosition, 0.05f, -20.0f, 20.0f, "%.2f");
        ImGui::SliderFloat("Yaw (degrees)", &cameraYaw, -180.0f, 180.0f);
        ImGui::SliderFloat("Pitch (degrees)", &cameraPitch, -89.0f, 89.0f);
        if (perspectiveProjection) {
            ImGui::SliderFloat("Field of view", &cameraFov, 20.0f, 100.0f, "%.0f deg");
        } else {
            ImGui::SliderFloat("Orthographic scale", &cameraOrthoSize, 1.0f, 12.0f);
        }
        if (ImGui::Button("Reset camera")) {
            cameraPosition[0] = 3.2f; cameraPosition[1] = 2.2f; cameraPosition[2] = 5.2f;
            cameraYaw = -121.6f; cameraPitch = -19.0f; cameraFov = 45.0f;
            cameraOrthoSize = 3.5f;
        }
    }

    if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat3("Light direction", lightDirection, -1.0f, 1.0f, "%.2f");
        ImGui::ColorEdit3("Light color", lightColor);
        ImGui::SliderFloat("Light intensity", &lightIntensity, 0.0f, 5.0f);
    }

    if (ImGui::CollapsingHeader("Ambient light", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Ambient color", ambientColor);
        ImGui::SliderFloat("Ambient intensity", &ambientIntensity, 0.0f, 1.0f);
    }

    if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Albedo", albedo);
        ImGui::ColorEdit3("Specular color", specularColor);
        ImGui::SliderFloat("Shininess", &shininess, 2.0f, 256.0f, "%.0f");
    }

    ImGui::End();

    const glm::vec3 eye(cameraPosition[0], cameraPosition[1], cameraPosition[2]);
    const float yaw = glm::radians(cameraYaw);
    const float pitch = glm::radians(cameraPitch);
    const glm::vec3 forward = glm::normalize(glm::vec3(
        std::cos(yaw) * std::cos(pitch),
        std::sin(pitch),
        std::sin(yaw) * std::cos(pitch)));
    transforms.view = glm::lookAtRH(eye, eye + forward, glm::vec3(0, 1, 0));

    transforms.cameraPosition = glm::vec4(eye, 1.0f);
    glm::vec3 rayDirection(lightDirection[0], lightDirection[1], lightDirection[2]);
    if (glm::dot(rayDirection, rayDirection) < 0.0001f) rayDirection = glm::vec3(0, -1, 0);
    transforms.lightDirection = glm::vec4(glm::normalize(rayDirection), 0.0f);
    transforms.lightColorIntensity = glm::vec4(lightColor[0], lightColor[1], lightColor[2], lightIntensity);
    transforms.ambientColorIntensity = glm::vec4(ambientColor[0], ambientColor[1], ambientColor[2], ambientIntensity);
    transforms.albedo = glm::vec4(albedo[0], albedo[1], albedo[2], 1.0f);
    transforms.specularColorShininess = glm::vec4(specularColor[0], specularColor[1], specularColor[2], shininess);
}

void render(const graphics::internal::FrameData& fd) {
    auto& context = graphics::internal::context;
    const VkExtent2D extent = context.swapchain_extent;
    if (fd.command_buffer == VK_NULL_HANDLE || fd.framebuffer == VK_NULL_HANDLE) {
        throw std::runtime_error("Invalid frame data");
    }

    updateProjection(extent);
    if (vmaCopyMemoryToAllocation(context.allocator, &transforms, uniformAllocation,
                                  0, sizeof(transforms)) != VK_SUCCESS) {
        throw std::runtime_error("Failed to update matrices");
    }

    if (vkResetCommandBuffer(fd.command_buffer, 0) != VK_SUCCESS) {
        throw std::runtime_error("Failed to reset command buffer");
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(fd.command_buffer, &beginInfo) != VK_SUCCESS) {
        throw std::runtime_error("Failed to begin command buffer");
    }

    VkClearValue clearValues[2]{};
    clearValues[0].color = {{0.025f, 0.03f, 0.04f, 1.0f}};
    clearValues[1].depthStencil = {1.0f, 0};

    VkRenderPassBeginInfo renderPassInfo{};
    renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    renderPassInfo.renderPass = context.render_pass;
    renderPassInfo.framebuffer = fd.framebuffer;
    renderPassInfo.renderArea.extent = extent;
    renderPassInfo.clearValueCount = 2;
    renderPassInfo.pClearValues = clearValues;

    vkCmdBeginRenderPass(fd.command_buffer, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipeline);

    VkViewport viewport{};
    viewport.width = float(extent.width);
    viewport.height = float(extent.height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);

    VkRect2D scissor{};
    scissor.extent = extent;
    vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
    const VkDeviceSize vertexOffset = 0;
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertexBuffer, &vertexOffset);
    vkCmdBindIndexBuffer(fd.command_buffer, indexBuffer, 0, VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexed(fd.command_buffer,static_cast<uint32_t>(indices.size()),1, 0, 0, 0);

    vkCmdEndRenderPass(fd.command_buffer);
    if (vkEndCommandBuffer(fd.command_buffer) != VK_SUCCESS) {
        throw std::runtime_error("Failed to end command buffer");
    }
}

}
