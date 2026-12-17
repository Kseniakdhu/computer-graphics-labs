#include "application.hpp"

#include <imgui.h>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <array>
#include <cstring>
#include <limits>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <vk_mem_alloc.h>
#include <glm/glm.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/ext/matrix_clip_space.hpp>


#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace application {

struct SceneUniform {
    glm::mat4 model;
    glm::mat4 view;
    glm::mat4 projection;
    glm::mat4 lightViewProjection;
    glm::vec4 cameraPosition;
    glm::vec4 lightDirection;
    glm::vec4 lightColorIntensity;
    glm::vec4 ambientColorIntensity;
    glm::vec4 albedo;
    glm::vec4 atlasRegion;
    glm::vec4 uvRepeat;
    glm::vec4 specularColorShininess;
    glm::vec4 shadowParameters;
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
float textureTint[3] = {1.0f, 1.0f, 1.0f};
bool showFloor = true;
bool showWall = true;
bool showSmallBox = true;
constexpr uint32_t objectCount = 4;
std::array<SceneUniform, objectCount> objectUniforms{};
float specularColor[3] = {1.0f, 0.95f, 0.88f};
float shininess = 48.0f;


constexpr uint32_t shadowResolution = 2048;
bool shadowsEnabled = true;
float shadowArea = 7.0f;
float shadowDepthBias = 0.0012f;
float shadowSlopeBias = 1.4f;

bool animationPlaying = false;
float animationSpeed = 1.0f;
float trajectoryRadius = 0.65f;
float trajectoryHeight = 0.35f;
float rotationSpeed = 70.0f;
double animationTime = 0.0;
double previousFrameTime = 0.0;
bool hasPreviousFrameTime = false;
float rotationAngle = 0.0f;

VkBuffer uniformBuffer = VK_NULL_HANDLE;
VmaAllocation uniformAllocation = VK_NULL_HANDLE;
VkDeviceSize uniformStride = 0;
VkImage textureImage = VK_NULL_HANDLE;
VmaAllocation textureAllocation = VK_NULL_HANDLE;
VkImageView textureImageView = VK_NULL_HANDLE;
VkSampler textureSampler = VK_NULL_HANDLE;
VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
VkPipeline graphicsPipeline = VK_NULL_HANDLE;
VkPipeline shadowPipeline = VK_NULL_HANDLE;
VkImage shadowImage = VK_NULL_HANDLE;
VmaAllocation shadowAllocation = VK_NULL_HANDLE;
VkImageView shadowImageView = VK_NULL_HANDLE;
VkSampler shadowSampler = VK_NULL_HANDLE;
VkFormat shadowDepthFormat = VK_FORMAT_UNDEFINED;
bool shadowImageInitialized = false;
VkBuffer indexBuffer = VK_NULL_HANDLE;
VmaAllocation indexAllocation = VK_NULL_HANDLE;
VkBuffer vertexBuffer = VK_NULL_HANDLE;
VmaAllocation vertexAllocation = VK_NULL_HANDLE;

struct Vertex {
    glm::vec3 pos;
    glm::vec3 normal;
    glm::vec2 uv;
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
            constexpr glm::vec2 uv[4] = { {0.f, 0.f}, {1.f, 0.f}, {1.f, 1.f}, {0.f, 1.f} };
            result[face * 4 + i] = {corners[faces[face][i]], normal, uv[i]};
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


struct ImagePixels {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> rgba;
};

ImagePixels loadTextureImage(const std::string& filename) {
    int width = 0, height = 0, sourceChannels = 0;
    stbi_uc* data = stbi_load(filename.c_str(), &width, &height, &sourceChannels, STBI_rgb_alpha);
    if (!data) {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error("Cannot load texture " + filename + ": " +
                                 (reason ? reason : "unknown error"));
    }
    ImagePixels image;
    image.width = static_cast<uint32_t>(width);
    image.height = static_cast<uint32_t>(height);
    image.rgba.assign(data, data + static_cast<size_t>(width) * height * 4);
    stbi_image_free(data);
    return image;
}

template <typename Record>
void submitUpload(Record record) {
    auto& ctx = graphics::internal::context;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = ctx.graphics_queue_index;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    if (vkCreateCommandPool(ctx.device, &poolInfo, nullptr, &pool) != VK_SUCCESS)
        throw std::runtime_error("Failed to create upload command pool");
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    try {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(ctx.device, &ai, &cmd) != VK_SUCCESS)
            throw std::runtime_error("Failed to allocate upload command buffer");
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS)
            throw std::runtime_error("Failed to begin upload command buffer");
        record(cmd);
        if (vkEndCommandBuffer(cmd) != VK_SUCCESS)
            throw std::runtime_error("Failed to end upload command buffer");
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        if (vkQueueSubmit(ctx.graphics_queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS ||
            vkQueueWaitIdle(ctx.graphics_queue) != VK_SUCCESS)
            throw std::runtime_error("GPU upload failed");
    } catch (...) {
        vkDestroyCommandPool(ctx.device, pool, nullptr);
        throw;
    }
    vkDestroyCommandPool(ctx.device, pool, nullptr);
}

void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VmaAllocationCreateFlags flags,
                  VmaMemoryUsage memory, VkBuffer& outBuffer, VmaAllocation& outAllocation) {
    auto& ctx = graphics::internal::context;
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocation{};
    allocation.usage = memory;
    allocation.flags = flags;
    if (vmaCreateBuffer(ctx.allocator, &info, &allocation, &outBuffer, &outAllocation, nullptr) != VK_SUCCESS)
        throw std::runtime_error("Failed to create GPU buffer");
}

void uploadDeviceBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
                        VkBuffer& target, VmaAllocation& targetAlloc) {
    auto& ctx = graphics::internal::context;
    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation stagingAlloc = VK_NULL_HANDLE;
    createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                 VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                 VMA_MEMORY_USAGE_AUTO, staging, stagingAlloc);
    try {
        if (vmaCopyMemoryToAllocation(ctx.allocator, data, stagingAlloc, 0, size) != VK_SUCCESS)
            throw std::runtime_error("Cannot write staging buffer");
        createBuffer(size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0,
                     VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, target, targetAlloc);
        submitUpload([&](VkCommandBuffer cmd) {
            VkBufferCopy region{0, 0, size};
            vkCmdCopyBuffer(cmd, staging, target, 1, &region);
        });
    } catch (...) {
        vmaDestroyBuffer(ctx.allocator, staging, stagingAlloc);
        throw;
    }
    vmaDestroyBuffer(ctx.allocator, staging, stagingAlloc);
}

void uploadTexture(const ImagePixels& pixels) {
    auto& ctx = graphics::internal::context;
    const VkDeviceSize bytes = pixels.rgba.size();
    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation stagingAlloc = VK_NULL_HANDLE;
    createBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                 VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                 VMA_MEMORY_USAGE_AUTO, staging, stagingAlloc);
    try {
        if (vmaCopyMemoryToAllocation(ctx.allocator, pixels.rgba.data(), stagingAlloc, 0, bytes) != VK_SUCCESS)
            throw std::runtime_error("Cannot upload texture pixels to staging buffer");
        VkImageCreateInfo imageInfo{};
        imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        imageInfo.imageType = VK_IMAGE_TYPE_2D;
        imageInfo.extent = {pixels.width, pixels.height, 1};
        imageInfo.mipLevels = 1;
        imageInfo.arrayLayers = 1;
        imageInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
        imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
        imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
        imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo imageAlloc{};
        imageAlloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (vmaCreateImage(ctx.allocator, &imageInfo, &imageAlloc,
                           &textureImage, &textureAllocation, nullptr) != VK_SUCCESS)
            throw std::runtime_error("Cannot allocate texture image in VRAM");
        submitUpload([&](VkCommandBuffer cmd) {
            VkImageMemoryBarrier first{};
            first.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            first.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            first.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            first.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            first.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            first.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            first.image = textureImage;
            first.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            first.subresourceRange.levelCount = 1;
            first.subresourceRange.layerCount = 1;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &first);
            VkBufferImageCopy copy{};
            copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            copy.imageSubresource.layerCount = 1;
            copy.imageExtent = {pixels.width, pixels.height, 1};
            vkCmdCopyBufferToImage(cmd, staging, textureImage,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            VkImageMemoryBarrier second = first;
            second.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            second.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            second.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            second.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &second);
        });
    } catch (...) {
        vmaDestroyBuffer(ctx.allocator, staging, stagingAlloc);
        throw;
    }
    vmaDestroyBuffer(ctx.allocator, staging, stagingAlloc);

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = textureImage;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.layerCount = 1;
    if (vkCreateImageView(ctx.device, &viewInfo, nullptr, &textureImageView) != VK_SUCCESS)
        throw std::runtime_error("Cannot create texture image view");

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.minLod = 0.f;
    samplerInfo.maxLod = 0.f;
    samplerInfo.maxAnisotropy = 1.f;
    if (vkCreateSampler(ctx.device, &samplerInfo, nullptr, &textureSampler) != VK_SUCCESS)
        throw std::runtime_error("Cannot create texture sampler");
}

void createShadowResources() {
    auto& ctx = graphics::internal::context;
    const VkFormat formats[] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM};
    const VkFormatFeatureFlags needed = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    for (VkFormat candidate : formats) {
        VkFormatProperties props{};
        vkGetPhysicalDeviceFormatProperties(ctx.physical_device, candidate, &props);
        if ((props.optimalTilingFeatures & needed) == needed) {
            shadowDepthFormat = candidate;
            break;
        }
    }
    if (shadowDepthFormat == VK_FORMAT_UNDEFINED)
        throw std::runtime_error("GPU lacks a sampleable depth attachment format");

    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = shadowDepthFormat;
    imageInfo.extent = {shadowResolution, shadowResolution, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(ctx.allocator, &imageInfo, &allocationInfo,
                       &shadowImage, &shadowAllocation, nullptr) != VK_SUCCESS)
        throw std::runtime_error("Cannot create shadow depth image");

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = shadowImage;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = shadowDepthFormat;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.layerCount = 1;
    if (vkCreateImageView(ctx.device, &viewInfo, nullptr, &shadowImageView) != VK_SUCCESS)
        throw std::runtime_error("Cannot create shadow image view");

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_NEAREST;
    samplerInfo.minFilter = VK_FILTER_NEAREST;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    samplerInfo.compareEnable = VK_TRUE;
    samplerInfo.compareOp = VK_COMPARE_OP_LESS;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = 0.0f;
    samplerInfo.maxAnisotropy = 1.0f;
    if (vkCreateSampler(ctx.device, &samplerInfo, nullptr, &shadowSampler) != VK_SUCCESS)
        throw std::runtime_error("Cannot create depth-comparison sampler");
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
    VkShaderModule shadowVertShaderModule = VK_NULL_HANDLE;

    try {
        const auto vertShaderCode = readFile("shaders/shader.vert.spv");
        const auto fragShaderCode = readFile("shaders/shader.frag.spv");
        const auto shadowVertShaderCode = readFile("shaders/shadow.vert.spv");
        vertShaderModule = createShaderModule(vertShaderCode, device);
        fragShaderModule = createShaderModule(fragShaderCode, device);
        shadowVertShaderModule = createShaderModule(shadowVertShaderCode, device);
        createShadowResources();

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
        VkPipelineShaderStageCreateInfo shadowStage = vertStage;
        shadowStage.module = shadowVertShaderModule;

        VkVertexInputBindingDescription vertexBinding{};
        vertexBinding.binding = 0;
        vertexBinding.stride = sizeof(Vertex);
        vertexBinding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

        VkVertexInputAttributeDescription vertexAttributes[3]{};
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
        vertexAttributes[2].binding = 0;
        vertexAttributes[2].location = 2;
        vertexAttributes[2].format = VK_FORMAT_R32G32_SFLOAT;
        vertexAttributes[2].offset = offsetof(Vertex, uv);
        vertexInput.vertexAttributeDescriptionCount = 3;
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
        matrixBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        matrixBinding.descriptorCount = 1;
        matrixBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutBinding textureBinding{};
        textureBinding.binding = 1;
        textureBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        textureBinding.descriptorCount = 1;
        textureBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutBinding shadowBinding{};
        shadowBinding.binding = 2;
        shadowBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        shadowBinding.descriptorCount = 1;
        shadowBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutBinding bindings[] = {matrixBinding, textureBinding, shadowBinding};

        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.bindingCount = 3;
        layoutInfo.pBindings = bindings;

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

        VkPipelineRasterizationStateCreateInfo shadowRasterization = rasterization;
        shadowRasterization.depthBiasEnable = VK_TRUE;
        VkPipelineDepthStencilStateCreateInfo shadowDepthState = depthStencil;
        shadowDepthState.depthTestEnable = VK_TRUE;
        shadowDepthState.depthWriteEnable = VK_TRUE;
        shadowDepthState.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendStateCreateInfo shadowBlend{};
        shadowBlend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        shadowBlend.attachmentCount = 0;
        shadowBlend.pAttachments = nullptr;
        VkDynamicState shadowDynamicStates[] = {
            VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS
        };
        VkPipelineDynamicStateCreateInfo shadowDynamicState = dynamicState;
        shadowDynamicState.dynamicStateCount = 3;
        shadowDynamicState.pDynamicStates = shadowDynamicStates;
        VkPipelineRenderingCreateInfo dynamicRenderingInfo{};
        dynamicRenderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        dynamicRenderingInfo.colorAttachmentCount = 0;
        dynamicRenderingInfo.depthAttachmentFormat = shadowDepthFormat;
        VkGraphicsPipelineCreateInfo shadowPipelineInfo = graphicsPipelineCreateInfo;
        shadowPipelineInfo.pNext = &dynamicRenderingInfo;
        shadowPipelineInfo.stageCount = 1;
        shadowPipelineInfo.pStages = &shadowStage;
        shadowPipelineInfo.pRasterizationState = &shadowRasterization;
        shadowPipelineInfo.pDepthStencilState = &shadowDepthState;
        shadowPipelineInfo.pColorBlendState = &shadowBlend;
        shadowPipelineInfo.pDynamicState = &shadowDynamicState;
        shadowPipelineInfo.renderPass = VK_NULL_HANDLE;
        shadowPipelineInfo.subpass = 0;
        if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1,
                                      &shadowPipelineInfo, nullptr,
                                      &shadowPipeline) != VK_SUCCESS)
            throw std::runtime_error("Failed to create dynamic-rendering shadow pipeline");

        vkDestroyShaderModule(device, vertShaderModule, nullptr);
        vkDestroyShaderModule(device, fragShaderModule, nullptr);
        vkDestroyShaderModule(device, shadowVertShaderModule, nullptr);
        vertShaderModule = VK_NULL_HANDLE;
        fragShaderModule = VK_NULL_HANDLE;
        shadowVertShaderModule = VK_NULL_HANDLE;

        uploadDeviceBuffer(vertices.data(), sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                           vertexBuffer, vertexAllocation);
        uploadDeviceBuffer(indices.data(), sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                           indexBuffer, indexAllocation);

        uploadTexture(loadTextureImage("textures/scene_atlas.bmp"));

        transforms.model = glm::mat4(1.0f);
        transforms.view = glm::mat4(1.0f);
        updateProjection(context.swapchain_extent);

        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(context.physical_device, &properties);
        const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
        uniformStride = alignment == 0 ? sizeof(SceneUniform)
            : ((sizeof(SceneUniform) + alignment - 1) / alignment) * alignment;
        createBuffer(uniformStride * objectCount, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                     VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                     VMA_MEMORY_USAGE_AUTO, uniformBuffer, uniformAllocation);
        if (vmaCopyMemoryToAllocation(context.allocator, &transforms, uniformAllocation,
                                      0, sizeof(transforms)) != VK_SUCCESS)
            throw std::runtime_error("Failed to upload uniforms");

        VkDescriptorPoolSize poolSizes[2]{};
        poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        poolSizes[0].descriptorCount = 1;
        poolSizes[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        poolSizes[1].descriptorCount = 2;
        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = 2;
        poolInfo.pPoolSizes = poolSizes;
        if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS)
            throw std::runtime_error("Failed to create descriptor pool");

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

        VkDescriptorImageInfo imageInfo{};
        imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        imageInfo.imageView = textureImageView;
        imageInfo.sampler = textureSampler;
        VkDescriptorImageInfo shadowInfo{};
        shadowInfo.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        shadowInfo.imageView = shadowImageView;
        shadowInfo.sampler = shadowSampler;
        VkWriteDescriptorSet writes[3]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = descriptorSet;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        writes[0].pBufferInfo = &bufferInfo;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = descriptorSet;
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[1].pImageInfo = &imageInfo;
        writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2].dstSet = descriptorSet;
        writes[2].dstBinding = 2;
        writes[2].descriptorCount = 1;
        writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[2].pImageInfo = &shadowInfo;
        vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
        return true;
    } catch (const std::exception& error) {
        vkDestroyShaderModule(device, vertShaderModule, nullptr);
        vkDestroyShaderModule(device, fragShaderModule, nullptr);
        vkDestroyShaderModule(device, shadowVertShaderModule, nullptr);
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
    vkDestroyPipeline(context.device, shadowPipeline, nullptr);
    vkDestroySampler(context.device, shadowSampler, nullptr);
    vkDestroyImageView(context.device, shadowImageView, nullptr);
    if (shadowImage != VK_NULL_HANDLE)
        vmaDestroyImage(context.allocator, shadowImage, shadowAllocation);
    vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
    vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
    vkDestroyDescriptorSetLayout(context.device, descriptorSetLayout, nullptr);
    vkDestroySampler(context.device, textureSampler, nullptr);
    vkDestroyImageView(context.device, textureImageView, nullptr);
    if (textureImage != VK_NULL_HANDLE)
        vmaDestroyImage(context.allocator, textureImage, textureAllocation);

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
    shadowPipeline = VK_NULL_HANDLE;
    shadowSampler = VK_NULL_HANDLE;
    shadowImageView = VK_NULL_HANDLE;
    shadowImage = VK_NULL_HANDLE;
    shadowAllocation = VK_NULL_HANDLE;
    shadowDepthFormat = VK_FORMAT_UNDEFINED;
    shadowImageInitialized = false;
    descriptorPool = VK_NULL_HANDLE;
    descriptorSet = VK_NULL_HANDLE;
    pipelineLayout = VK_NULL_HANDLE;
    descriptorSetLayout = VK_NULL_HANDLE;
    uniformBuffer = VK_NULL_HANDLE;
    uniformAllocation = VK_NULL_HANDLE;
    uniformStride = 0;
    textureSampler = VK_NULL_HANDLE;
    textureImageView = VK_NULL_HANDLE;
    textureImage = VK_NULL_HANDLE;
    textureAllocation = VK_NULL_HANDLE;
    indexBuffer = VK_NULL_HANDLE;
    indexAllocation = VK_NULL_HANDLE;
    vertexBuffer = VK_NULL_HANDLE;
    vertexAllocation = VK_NULL_HANDLE;
}

void update(double time) {
    const double deltaTime = hasPreviousFrameTime ? glm::clamp(time - previousFrameTime, 0.0, 0.1) : 0.0;
    previousFrameTime = time;
    hasPreviousFrameTime = true;

    ImGui::SetNextWindowSize(ImVec2(440, 630), ImGuiCond_FirstUseEver);
    ImGui::Begin("Lab 4 - Shadow mapping");
    if (ImGui::CollapsingHeader("Scene decorations", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Wooden floor", &showFloor);
        ImGui::Checkbox("Brick wall", &showWall);
        ImGui::Checkbox("Background box", &showSmallBox);
    }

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
        ImGui::ColorEdit3("Texture tint", textureTint);
        ImGui::ColorEdit3("Specular color", specularColor);
        ImGui::SliderFloat("Shininess", &shininess, 2.0f, 256.0f, "%.0f");
    }

    if (ImGui::CollapsingHeader("Shadow mapping (Lab 4)", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Enable shadows", &shadowsEnabled);
        ImGui::SliderFloat("Shadow area (half size)", &shadowArea, 3.0f, 18.0f, "%.1f");
        ImGui::SliderFloat("Depth bias", &shadowDepthBias, 0.0f, 0.010f, "%.4f");
        ImGui::SliderFloat("Raster slope bias", &shadowSlopeBias, 0.0f, 4.0f, "%.2f");
    }

    if (ImGui::CollapsingHeader("Lab 1 animation (optional)")) {
        if (ImGui::Button(animationPlaying ? "Pause animation" : "Play animation")) {
            animationPlaying = !animationPlaying;
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset animation")) {
            animationTime = 0.0;
            rotationAngle = 0.0f;
        }
        ImGui::SliderFloat("Animation speed", &animationSpeed, 0.0f, 3.0f);
        ImGui::SliderFloat("Trajectory radius", &trajectoryRadius, 0.0f, 1.5f);
        ImGui::SliderFloat("Vertical amplitude", &trajectoryHeight, 0.0f, 1.0f);
        ImGui::SliderFloat("Rotation (deg/s)", &rotationSpeed, -180.0f, 180.0f);
    }
    ImGui::End();

    if (animationPlaying) {
        animationTime += deltaTime * static_cast<double>(animationSpeed);
        rotationAngle += static_cast<float>(deltaTime) * animationSpeed * rotationSpeed;
    }

    const float phase = static_cast<float>(animationTime);
    const glm::vec3 position(
        trajectoryRadius * (std::cos(phase) + 0.25f * std::cos(3.0f * phase) - 1.25f),
        trajectoryHeight * std::sin(2.0f * phase),
        trajectoryRadius * (std::sin(phase) - 0.25f * std::sin(3.0f * phase)));

    transforms.model = glm::translate(glm::mat4(1.0f), position + glm::vec3(0.0f, 0.8f, 0.0f));
    transforms.model = glm::rotate(transforms.model, glm::radians(rotationAngle), glm::vec3(0, 1, 0));
    transforms.model = glm::rotate(transforms.model, glm::radians(rotationAngle * 0.45f), glm::vec3(1, 0, 0));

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
    const glm::vec3 sunRays = glm::normalize(rayDirection);
    transforms.lightDirection = glm::vec4(sunRays, 0.0f);

    const glm::vec3 sunTarget(0.0f, 0.0f, -0.5f);
    const glm::vec3 sunEye = sunTarget - sunRays * 16.0f;
    const glm::vec3 sunUp = std::abs(glm::dot(sunRays, glm::vec3(0, 1, 0))) > 0.98f
                            ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);
    const glm::mat4 sunView = glm::lookAtRH(sunEye, sunTarget, sunUp);
    glm::mat4 sunProjection = glm::orthoRH_ZO(-shadowArea, shadowArea,
                                               -shadowArea, shadowArea, 0.1f, 40.0f);
    sunProjection[1][1] *= -1.0f;
    transforms.lightViewProjection = sunProjection * sunView;
    transforms.shadowParameters = glm::vec4(shadowsEnabled ? 1.0f : 0.0f,
                                            shadowDepthBias, 0.0f, 0.0f);
    transforms.lightColorIntensity = glm::vec4(lightColor[0], lightColor[1], lightColor[2], lightIntensity);
    transforms.ambientColorIntensity = glm::vec4(ambientColor[0], ambientColor[1], ambientColor[2], ambientIntensity);
    transforms.albedo = glm::vec4(textureTint[0], textureTint[1], textureTint[2], 1.0f);
    transforms.specularColorShininess = glm::vec4(specularColor[0], specularColor[1], specularColor[2], shininess);

    const auto atlas = [](int section) {
        return glm::vec4((section * 256.0f + 2.0f) / 768.0f,
                         2.0f / 256.0f, 252.0f / 768.0f, 252.0f / 256.0f);
    };
    objectUniforms[0] = transforms;
    objectUniforms[0].atlasRegion = atlas(0);
    objectUniforms[0].uvRepeat = glm::vec4(1.0f, 1.0f, 0.0f, 0.0f);

    objectUniforms[1] = transforms;
    objectUniforms[1].model = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -0.9f, 0.0f));
    objectUniforms[1].model = glm::scale(objectUniforms[1].model, glm::vec3(4.3f, 0.15f, 4.3f));
    objectUniforms[1].atlasRegion = atlas(1);
    objectUniforms[1].uvRepeat = glm::vec4(5.0f, 5.0f, 0.0f, 0.0f);
    objectUniforms[1].albedo = glm::vec4(0.92f, 0.84f, 0.72f, 1.0f);
    objectUniforms[1].specularColorShininess = glm::vec4(0.18f, 0.16f, 0.13f, 20.0f);

    objectUniforms[2] = transforms;
    objectUniforms[2].model = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.42f, -3.3f));
    objectUniforms[2].model = glm::scale(objectUniforms[2].model, glm::vec3(4.3f, 2.35f, 0.12f));
    objectUniforms[2].atlasRegion = atlas(2);
    objectUniforms[2].uvRepeat = glm::vec4(6.0f, 3.0f, 0.0f, 0.0f);
    objectUniforms[2].albedo = glm::vec4(0.85f, 0.92f, 1.0f, 1.0f);
    objectUniforms[2].specularColorShininess = glm::vec4(0.10f, 0.10f, 0.10f, 12.0f);


    objectUniforms[3] = transforms;
    objectUniforms[3].model = glm::translate(glm::mat4(1.0f), glm::vec3(-2.35f, -0.46f, -0.65f));
    objectUniforms[3].model = glm::rotate(objectUniforms[3].model, glm::radians(23.0f), glm::vec3(0, 1, 0));
    objectUniforms[3].model = glm::scale(objectUniforms[3].model, glm::vec3(0.48f, 0.72f, 0.55f));
    objectUniforms[3].atlasRegion = atlas(0);
    objectUniforms[3].uvRepeat = glm::vec4(1.0f, 1.0f, 0.0f, 0.0f);
    objectUniforms[3].albedo = glm::vec4(0.75f, 0.95f, 0.96f, 1.0f);


}


void renderShadowPass(VkCommandBuffer cmd) {
    VkImageMemoryBarrier toDepth{};
    toDepth.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toDepth.srcAccessMask = shadowImageInitialized ? VK_ACCESS_SHADER_READ_BIT : 0;
    toDepth.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    toDepth.oldLayout = shadowImageInitialized
        ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    toDepth.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    toDepth.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDepth.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDepth.image = shadowImage;
    toDepth.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    toDepth.subresourceRange.levelCount = 1;
    toDepth.subresourceRange.layerCount = 1;
    vkCmdPipelineBarrier(cmd,
        shadowImageInitialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        0, 0, nullptr, 0, nullptr, 1, &toDepth);

    VkRenderingAttachmentInfo depthAttachment{};
    depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depthAttachment.imageView = shadowImageView;
    depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depthAttachment.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    rendering.renderArea.extent = {shadowResolution, shadowResolution};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 0;
    rendering.pDepthAttachment = &depthAttachment;
    vkCmdBeginRendering(cmd, &rendering);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);

    VkViewport viewport{};
    viewport.width = static_cast<float>(shadowResolution);
    viewport.height = static_cast<float>(shadowResolution);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    VkRect2D scissor{};
    scissor.extent = {shadowResolution, shadowResolution};
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdSetDepthBias(cmd, 0.0f, 0.0f, shadowSlopeBias);

    const VkDeviceSize vertexOffset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertexBuffer, &vertexOffset);
    vkCmdBindIndexBuffer(cmd, indexBuffer, 0, VK_INDEX_TYPE_UINT16);
    const bool visible[objectCount] = {true, showFloor, showWall, showSmallBox};
    for (uint32_t i = 0; i < objectCount; ++i) {
        if (!visible[i]) continue;
        const VkDeviceSize byteOffset = uniformStride * i;
        if (byteOffset > std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("Shadow dynamic UBO offset exceeds uint32 range");
        const uint32_t offset = static_cast<uint32_t>(byteOffset);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipelineLayout, 0, 1, &descriptorSet, 1, &offset);
        vkCmdDrawIndexed(cmd, static_cast<uint32_t>(indices.size()), 1, 0, 0, 0);
    }
    vkCmdEndRendering(cmd);

    VkImageMemoryBarrier toSample = toDepth;
    toSample.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    toSample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    toSample.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    toSample.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &toSample);
    shadowImageInitialized = true;
}

void render(const graphics::internal::FrameData& fd) {
    auto& context = graphics::internal::context;
    const VkExtent2D extent = context.swapchain_extent;
    if (fd.command_buffer == VK_NULL_HANDLE || fd.framebuffer == VK_NULL_HANDLE) {
        throw std::runtime_error("Invalid frame data");
    }

    updateProjection(extent);
    for (uint32_t i = 0; i < objectCount; ++i) {
        objectUniforms[i].projection = transforms.projection;
        const VkDeviceSize offset = uniformStride * i;
        if (vmaCopyMemoryToAllocation(context.allocator, &objectUniforms[i],
                                      uniformAllocation, offset, sizeof(SceneUniform)) != VK_SUCCESS)
            throw std::runtime_error("Failed to update object uniforms");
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

    renderShadowPass(fd.command_buffer);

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

    const VkDeviceSize vertexOffset = 0;
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertexBuffer, &vertexOffset);
    vkCmdBindIndexBuffer(fd.command_buffer, indexBuffer, 0, VK_INDEX_TYPE_UINT16);
    const bool visible[objectCount] = {true, showFloor, showWall, showSmallBox};
    for (uint32_t i = 0; i < objectCount; ++i) {
        if (!visible[i]) continue;
        const VkDeviceSize byteOffset = uniformStride * i;
        if (byteOffset > std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("Dynamic uniform offset exceeds uint32 range");
        const uint32_t dynamicOffset = static_cast<uint32_t>(byteOffset);
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipelineLayout, 0, 1, &descriptorSet, 1, &dynamicOffset);
        vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(indices.size()), 1, 0, 0, 0);
    }

    vkCmdEndRenderPass(fd.command_buffer);
    if (vkEndCommandBuffer(fd.command_buffer) != VK_SUCCESS) {
    throw std::runtime_error("Failed to end command buffer");
}
}

}
