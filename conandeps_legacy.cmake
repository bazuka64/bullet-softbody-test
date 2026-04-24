message(STATUS "Conan: Using CMakeDeps conandeps_legacy.cmake aggregator via include()")
message(STATUS "Conan: It is recommended to use explicit find_package() per dependency instead")

find_package(Bullet)
find_package(glfw3)
find_package(glew)
find_package(glm)
find_package(stb)

set(CONANDEPS_LEGACY  Bullet::Bullet  glfw  GLEW::GLEW  glm::glm  stb::stb )