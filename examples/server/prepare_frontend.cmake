# Keep the patch and generated files out of the pinned frontend checkout.
file(REMOVE_RECURSE "${FRONTEND_BUILD_DIR}/src")
file(COPY "${FRONTEND_SOURCE_DIR}/" DESTINATION "${FRONTEND_BUILD_DIR}"
    PATTERN ".git" EXCLUDE
    PATTERN "dist" EXCLUDE
    PATTERN "node_modules" EXCLUDE)

get_filename_component(frontend_build_parent "${FRONTEND_BUILD_DIR}" DIRECTORY)
# The bundled frontend checkout can use CRLF on Windows.
execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${frontend_build_parent}"
        "${GIT_EXECUTABLE}" apply --ignore-space-change "${CMAKE_CURRENT_LIST_DIR}/frontend-video-cache-default.patch"
    WORKING_DIRECTORY "${FRONTEND_BUILD_DIR}"
    RESULT_VARIABLE patch_result)
if(NOT patch_result EQUAL 0)
    message(FATAL_ERROR "Failed to apply the video cache default patch to the bundled frontend.")
endif()
