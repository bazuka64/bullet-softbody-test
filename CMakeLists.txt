cmake_minimum_required(VERSION 3.20)
project(dakimakura CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Conan-generated target names (confirmed from Bullet-release-x86_64-data.cmake etc.)
#   Bullet  -> Bullet::Bullet
#   glfw3   -> glfw
#   glew    -> GLEW::GLEW
#   glm     -> glm::glm
find_package(Bullet  REQUIRED)
find_package(glfw3   REQUIRED)
find_package(glew    REQUIRED)
find_package(glm     REQUIRED)
find_package(OpenGL  REQUIRED)
find_package(stb     REQUIRED)

add_executable(dakimakura main.cpp)

target_link_libraries(dakimakura PRIVATE
    Bullet::Bullet
    glfw
    GLEW::GLEW
    glm::glm
    OpenGL::GL
    stb::stb
)

if(MSVC)
    target_compile_options(dakimakura PRIVATE /W3 /utf-8)
    target_compile_definitions(dakimakura PRIVATE NOMINMAX _USE_MATH_DEFINES)
else()
    target_compile_options(dakimakura PRIVATE -Wall)
endif()
